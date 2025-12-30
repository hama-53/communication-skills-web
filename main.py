"""
Main pipeline runner for Communication Skills Assessment - Data Mining project

This script orchestrates the complete data science pipeline:
1. Data Cleaning
2. Exploratory Data Analysis
3. Machine Learning Model Training

Run with: python main.py
"""

import sys
from pathlib import Path

# Add src directory to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

def main():
    """Main pipeline execution function"""
    
    print("="*70)
    print("Communication Skills Assessment - Data Mining Pipeline")
    print("="*70)
    print()
    
    steps = [
        ("Cleaning data", "data_cleaning", "run_cleaning"),
        ("Running EDA", "eda", "run_eda"),
        ("Training model", "model", "run_model")
    ]
    
    completed_steps = []
    failed_steps = []
    
    for step_num, (step_name, module_name, function_name) in enumerate(steps, 1):
        try:
            print(f"[{step_num}/{len(steps)}] {step_name}...")
            print("-" * 70)
            
            # Import module and function
            module = __import__(module_name, fromlist=[function_name])
            function = getattr(module, function_name)
            
            # Execute function
            result = function()
            
            completed_steps.append(step_name)
            print(f"[OK] {step_name} completed successfully")
            print()
            
        except Exception as e:
            failed_steps.append((step_name, str(e)))
            print(f"\n[ERROR] Step failed: {step_name}")
            print(f"Error message: {str(e)}")
            print()
            
            # Optionally continue or stop
            # Uncomment the next line to stop on first error:
            # raise
    
    # Final summary
    print("="*70)
    print("PIPELINE EXECUTION SUMMARY")
    print("="*70)
    print(f"Completed steps: {len(completed_steps)}/{len(steps)}")
    
    if completed_steps:
        print("\n[OK] Successfully completed:")
        for step in completed_steps:
            print(f"  - {step}")
    
    if failed_steps:
        print("\n[ERROR] Failed steps:")
        for step_name, error in failed_steps:
            print(f"  - {step_name}: {error}")
        print("\n[ERROR] PIPELINE COMPLETED WITH ERRORS")
        return 1
    else:
        print("\n[SUCCESS] PIPELINE COMPLETED WITHOUT ERRORS")
        return 0

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)

