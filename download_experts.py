#!/usr/bin/env python
"""
Download all expert models specified in the configuration file.
Uses parallel downloading with progress tracking for efficiency.
"""

import os
import json
import argparse
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Optional, Tuple
import threading
import time
from datetime import datetime

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    AutoConfig,
    logging as transformers_logging
)
from huggingface_hub import (
    snapshot_download,
    HfApi,
    HfFolder,
    hf_hub_download,
    try_to_load_from_cache
)
from tqdm import tqdm
from tqdm.contrib.concurrent import thread_map
import requests
from colorama import init, Fore, Style

# Initialize colorama for colored output
init(autoreset=True)

# Set transformers logging level
transformers_logging.set_verbosity_error()


class ModelDownloader:
    """Handles downloading of individual models with progress tracking."""
    
    def __init__(
        self,
        cache_dir: Optional[str] = None,
        use_auth_token: Optional[str] = None,
        max_retries: int = 3
    ):
        self.cache_dir = cache_dir or os.path.expanduser("~/.cache/huggingface/hub")
        self.use_auth_token = use_auth_token or HfFolder.get_token()
        self.max_retries = max_retries
        self.api = HfApi()
        self.download_lock = threading.Lock()
        self.downloaded_models = []
        self.failed_models = []
    
    def check_model_exists(self, model_name: str) -> Tuple[bool, Optional[Dict]]:
        """Check if a model exists on HuggingFace Hub."""
        try:
            model_info = self.api.model_info(model_name, token=self.use_auth_token)
            return True, {
                'model_id': model_info.modelId,
                'size': getattr(model_info, 'size', None),
                'pipeline_tag': getattr(model_info, 'pipeline_tag', None),
                'gated': getattr(model_info, 'gated', False)
            }
        except Exception as e:
            return False, None
    
    def check_cached(self, model_name: str) -> bool:
        """Check if model is already cached locally."""
        try:
            # Check for model config in cache
            config_file = try_to_load_from_cache(
                model_name, 
                "config.json",
                cache_dir=self.cache_dir,
                use_auth_token=self.use_auth_token
            )
            return config_file is not None and Path(config_file).exists()
        except:
            return False
    
    def estimate_model_size(self, model_name: str) -> str:
        """Estimate model size for display."""
        # Common model size patterns
        if "7b" in model_name.lower() or "7B" in model_name:
            return "~13-14 GB"
        elif "8b" in model_name.lower() or "8B" in model_name:
            return "~15-16 GB"
        elif "13b" in model_name.lower() or "13B" in model_name:
            return "~25-26 GB"
        elif "30b" in model_name.lower() or "30B" in model_name:
            return "~60-65 GB"
        elif "70b" in model_name.lower() or "70B" in model_name:
            return "~130-140 GB"
        else:
            return "Unknown size"
    
    def download_model(
        self,
        model_name: str,
        download_tokenizer: bool = True,
        force_download: bool = False
    ) -> Dict[str, any]:
        """
        Download a single model with progress tracking.
        
        Args:
            model_name: HuggingFace model identifier
            download_tokenizer: Whether to also download tokenizer
            force_download: Force re-download even if cached
            
        Returns:
            Dictionary with download status and information
        """
        result = {
            'model_name': model_name,
            'success': False,
            'cached': False,
            'error': None,
            'download_time': 0
        }
        
        start_time = time.time()
        
        try:
            # Check if already cached
            if not force_download and self.check_cached(model_name):
                result['success'] = True
                result['cached'] = True
                result['download_time'] = time.time() - start_time
                return result
            
            # Check if model exists
            exists, model_info = self.check_model_exists(model_name)
            if not exists:
                result['error'] = f"Model {model_name} not found on HuggingFace Hub"
                return result
            
            # Handle gated models
            if model_info.get('gated') and not self.use_auth_token:
                result['error'] = (
                    f"Model {model_name} is gated. Please provide HuggingFace token "
                    "using --token or set HF_TOKEN environment variable"
                )
                return result
            
            # Download using snapshot_download for efficiency
            for retry in range(self.max_retries):
                try:
                    # Download model files
                    snapshot_download(
                        repo_id=model_name,
                        cache_dir=self.cache_dir,
                        use_auth_token=self.use_auth_token,
                        ignore_patterns=["*.md", "*.txt"] if not download_tokenizer else ["*.md"],
                        resume_download=True,
                        local_files_only=False,
                        max_workers=4  # Parallel file downloads
                    )
                    
                    result['success'] = True
                    result['download_time'] = time.time() - start_time
                    break
                    
                except Exception as e:
                    if retry < self.max_retries - 1:
                        time.sleep(2 ** retry)  # Exponential backoff
                    else:
                        result['error'] = str(e)
                        raise
            
        except Exception as e:
            result['error'] = str(e)
        
        return result
    
    def download_multiple(
        self,
        model_names: List[str],
        max_workers: int = 3,
        download_tokenizer: bool = True,
        force_download: bool = False
    ) -> List[Dict]:
        """
        Download multiple models in parallel with progress tracking.
        
        Args:
            model_names: List of model names to download
            max_workers: Maximum number of parallel downloads
            download_tokenizer: Whether to download tokenizers
            force_download: Force re-download even if cached
            
        Returns:
            List of download results
        """
        results = []
        
        # Create progress bars
        overall_pbar = tqdm(
            total=len(model_names),
            desc="Overall Progress",
            position=0,
            leave=True,
            bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]'
        )
        
        # Individual model progress bars
        model_pbars = {}
        for i, model_name in enumerate(model_names):
            model_pbars[model_name] = tqdm(
                total=100,
                desc=f"[{i+1}/{len(model_names)}] {model_name[:30]}...",
                position=i+1,
                leave=False,
                bar_format='{l_bar}{bar}| {percentage:3.0f}%'
            )
        
        def download_with_progress(model_name):
            """Wrapper to update progress bars during download."""
            pbar = model_pbars[model_name]
            
            # Check if cached
            if not force_download and self.check_cached(model_name):
                pbar.update(100)
                pbar.set_description(f"✓ {model_name[:30]}... (cached)")
                with self.download_lock:
                    self.downloaded_models.append(model_name)
                return {
                    'model_name': model_name,
                    'success': True,
                    'cached': True,
                    'error': None,
                    'download_time': 0
                }
            
            # Simulate progress for download (since snapshot_download doesn't provide callbacks)
            pbar.update(10)
            
            # Download the model
            result = self.download_model(
                model_name,
                download_tokenizer=download_tokenizer,
                force_download=force_download
            )
            
            # Update progress bar based on result
            if result['success']:
                pbar.update(90)
                pbar.set_description(f"✓ {model_name[:30]}... (completed)")
                with self.download_lock:
                    self.downloaded_models.append(model_name)
            else:
                pbar.set_description(f"✗ {model_name[:30]}... (failed)")
                with self.download_lock:
                    self.failed_models.append(model_name)
            
            return result
        
        # Download models in parallel
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_model = {
                executor.submit(download_with_progress, model_name): model_name
                for model_name in model_names
            }
            
            for future in as_completed(future_to_model):
                model_name = future_to_model[future]
                try:
                    result = future.result()
                    results.append(result)
                    overall_pbar.update(1)
                except Exception as e:
                    results.append({
                        'model_name': model_name,
                        'success': False,
                        'cached': False,
                        'error': str(e),
                        'download_time': 0
                    })
                    overall_pbar.update(1)
        
        # Close all progress bars
        overall_pbar.close()
        for pbar in model_pbars.values():
            pbar.close()
        
        return results


def load_config(config_path: str) -> Dict:
    """Load configuration file."""
    with open(config_path, 'r') as f:
        return json.load(f)


def print_summary(results: List[Dict], total_time: float):
    """Print download summary."""
    print("\n" + "=" * 80)
    print(f"{Fore.CYAN}{Style.BRIGHT}Download Summary{Style.RESET_ALL}")
    print("=" * 80)
    
    successful = [r for r in results if r['success']]
    cached = [r for r in successful if r['cached']]
    downloaded = [r for r in successful if not r['cached']]
    failed = [r for r in results if not r['success']]
    
    print(f"\n{Fore.GREEN}✓ Successful:{Style.RESET_ALL} {len(successful)}/{len(results)}")
    print(f"  - Cached: {len(cached)}")
    print(f"  - Downloaded: {len(downloaded)}")
    
    if failed:
        print(f"\n{Fore.RED}✗ Failed:{Style.RESET_ALL} {len(failed)}")
        for r in failed:
            print(f"  - {r['model_name']}: {r['error']}")
    
    print(f"\n{Fore.YELLOW}Total time:{Style.RESET_ALL} {total_time:.2f} seconds")
    
    if downloaded:
        avg_time = sum(r['download_time'] for r in downloaded) / len(downloaded)
        print(f"{Fore.YELLOW}Average download time:{Style.RESET_ALL} {avg_time:.2f} seconds per model")
    
    # Estimate disk usage
    print(f"\n{Fore.CYAN}Estimated disk usage:{Style.RESET_ALL}")
    for r in results:
        if r['success']:
            downloader = ModelDownloader()
            size = downloader.estimate_model_size(r['model_name'])
            status = "(cached)" if r['cached'] else "(downloaded)"
            print(f"  - {r['model_name']}: {size} {status}")


def main():
    """Main function to download all expert models."""
    parser = argparse.ArgumentParser(
        description='Download all expert models for MoT experiments'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='configs/routerdc_mot_config.json',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--cache-dir',
        type=str,
        default=None,
        help='Directory to cache models (default: ~/.cache/huggingface/hub)'
    )
    parser.add_argument(
        '--token',
        type=str,
        default=None,
        help='HuggingFace authentication token for gated models'
    )
    parser.add_argument(
        '--max-workers',
        type=int,
        default=3,
        help='Maximum number of parallel downloads (default: 3)'
    )
    parser.add_argument(
        '--force-download',
        action='store_true',
        help='Force re-download even if models are cached'
    )
    parser.add_argument(
        '--no-tokenizer',
        action='store_true',
        help='Skip downloading tokenizers'
    )
    parser.add_argument(
        '--models',
        nargs='+',
        help='Specific models to download (overrides config file)'
    )
    
    args = parser.parse_args()
    
    # Print header
    print(f"\n{Fore.CYAN}{Style.BRIGHT}Mixture of Thoughts - Expert Model Downloader{Style.RESET_ALL}")
    print("=" * 80)
    
    # Load model list
    if args.models:
        model_names = args.models
        print(f"Downloading specified models: {len(model_names)} models")
    else:
        try:
            config = load_config(args.config)
            model_names = config['expert_models']
            print(f"Loading models from config: {args.config}")
            print(f"Found {len(model_names)} expert models")
        except FileNotFoundError:
            print(f"{Fore.RED}Error: Configuration file not found: {args.config}{Style.RESET_ALL}")
            sys.exit(1)
        except KeyError:
            print(f"{Fore.RED}Error: 'expert_models' not found in configuration{Style.RESET_ALL}")
            sys.exit(1)
    
    # Set HF token from environment if not provided
    if not args.token:
        args.token = os.environ.get('HF_TOKEN', None)
        if args.token:
            print(f"{Fore.GREEN}Using HF_TOKEN from environment{Style.RESET_ALL}")
    
    # Display download plan
    print(f"\n{Fore.YELLOW}Download Plan:{Style.RESET_ALL}")
    print(f"  Models to process: {len(model_names)}")
    print(f"  Parallel downloads: {args.max_workers}")
    print(f"  Cache directory: {args.cache_dir or '~/.cache/huggingface/hub'}")
    print(f"  Force download: {args.force_download}")
    print(f"  Download tokenizers: {not args.no_tokenizer}")
    
    # List models
    print(f"\n{Fore.CYAN}Models to download:{Style.RESET_ALL}")
    for i, model_name in enumerate(model_names, 1):
        print(f"  {i}. {model_name}")
    
    # Confirm before downloading
    if not args.force_download:
        print(f"\n{Fore.YELLOW}Note: Models already cached will be skipped.{Style.RESET_ALL}")
    
    response = input(f"\n{Fore.GREEN}Proceed with download? (y/n): {Style.RESET_ALL}")
    if response.lower() != 'y':
        print("Download cancelled.")
        sys.exit(0)
    
    # Initialize downloader
    downloader = ModelDownloader(
        cache_dir=args.cache_dir,
        use_auth_token=args.token,
        max_retries=3
    )
    
    # Start downloading
    print(f"\n{Fore.GREEN}Starting downloads...{Style.RESET_ALL}\n")
    start_time = time.time()
    
    try:
        results = downloader.download_multiple(
            model_names=model_names,
            max_workers=args.max_workers,
            download_tokenizer=not args.no_tokenizer,
            force_download=args.force_download
        )
    except KeyboardInterrupt:
        print(f"\n{Fore.RED}Download interrupted by user{Style.RESET_ALL}")
        sys.exit(1)
    except Exception as e:
        print(f"\n{Fore.RED}Error during download: {e}{Style.RESET_ALL}")
        sys.exit(1)
    
    total_time = time.time() - start_time
    
    # Print summary
    print_summary(results, total_time)
    
    # Save download report
    report_path = Path("download_report.json")
    report = {
        'timestamp': datetime.now().isoformat(),
        'total_models': len(model_names),
        'successful': len([r for r in results if r['success']]),
        'failed': len([r for r in results if not r['success']]),
        'total_time_seconds': total_time,
        'results': results
    }
    
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"\n{Fore.GREEN}Download report saved to: {report_path}{Style.RESET_ALL}")
    
    # Exit with appropriate code
    if all(r['success'] for r in results):
        print(f"\n{Fore.GREEN}{Style.BRIGHT}✓ All downloads completed successfully!{Style.RESET_ALL}")
        sys.exit(0)
    else:
        print(f"\n{Fore.YELLOW}⚠ Some downloads failed. Check the report for details.{Style.RESET_ALL}")
        sys.exit(1)


if __name__ == "__main__":
    main()
