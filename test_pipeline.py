"""
Test Script for Credit Risk Modeling Pipeline (Final Version)

This script validates the entire pipeline with an end-to-end integration test,
ensuring all components (data loading, feature engineering, training, etc.)
work together as expected.
"""
import sys
import logging
from pathlib import Path
import matplotlib

# Use a non-interactive backend for Matplotlib to prevent plots from showing during tests
matplotlib.use('Agg')

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def test_imports():
    """Test if all modules can be imported"""
    logger.info("Testing imports...")
    try:
        import config
        from data_loader import CreditDataLoader
        from feature_engineering import CreditFeatureEngineer
        from model_trainer import CreditRiskModelTrainer
        from model_interpreter import ModelInterpreter
        import main
        logger.info("✅ All modules imported successfully")
        return True
    except ImportError as e:
        logger.error(f"❌ Import error: {e}")
        return False


def test_config():
    """Test configuration"""
    logger.info("\nTesting configuration...")
    try:
        import config
        # Ensure directories exist
        for directory in [config.DATA_DIR, config.MODEL_DIR, config.RESULTS_DIR]:
            assert Path(directory).exists(), f"Directory not created: {directory}"
        # Check key config values
        assert config.RANDOM_STATE == 42, "Random state not set correctly"
        assert config.DEFAULT_COST > 0, "Default cost not set"
        logger.info("✅ Configuration successful")
        return True
    except Exception as e:
        logger.error(f"❌ Configuration error: {e}", exc_info=True)
        return False


def test_full_pipeline_run():
    """
    Test running the main.py pipeline on a small sample.
    This is an integration test that verifies all components work together correctly.
    """
    logger.info("\nTesting full pipeline execution from main.py...")
    try:
        from main import CreditRiskPipeline
        # Initialize the pipeline with a small data fraction for a quick test
        pipeline = CreditRiskPipeline(use_real_data=False, sample_frac=0.05)
        
        # Run the pipeline with minimal settings
        results = pipeline.run_pipeline(
            resampling_strategies=['smote'], # Test one resampling strategy
            generate_reports=False # Skip generating plots to speed up the test
        )

        # Assert that the pipeline produced the expected outputs
        assert 'best_model' in results, "Pipeline did not produce a best model"
        assert 'test_metrics' in results, "Pipeline did not produce test metrics"
        assert results['test_metrics']['roc_auc'] > 0.5, "Model performs worse than random"

        logger.info("✅ Full pipeline execution successful")
        logger.info(f"  Best Model: {results['best_model_name']}")
        logger.info(f"  Test ROC-AUC: {results['test_metrics']['roc_auc']:.4f}")
        return True
    except Exception as e:
        logger.error(f"❌ Full pipeline execution error: {e}", exc_info=True)
        return False


def run_all_tests():
    """Run all tests in sequence"""
    logger.info("="*80 + "\nCREDIT RISK MODELING - PIPELINE TESTS\n" + "="*80)
    
    test_results = {}
    
    test_results['imports'] = test_imports()
    if not test_results['imports']:
        logger.error("🚫 Import test failed. Aborting further tests.")
        return False
        
    test_results['config'] = test_config()
    
    # The main, most important test: does the pipeline run end-to-end?
    test_results['full_pipeline_run'] = test_full_pipeline_run()

    # Summary
    logger.info("\n" + "="*80 + "\nTEST SUMMARY\n" + "="*80)
    
    passed = sum(test_results.values())
    total = len(test_results)
    
    for test_name, result in test_results.items():
        status = "✅ PASSED" if result else "❌ FAILED"
        logger.info(f"{test_name.upper():<35}: {status}")
    
    logger.info("="*80)
    logger.info(f"Results: {passed}/{total} tests passed")
    
    if passed == total:
        logger.info("\n🎉 ALL TESTS PASSED! The pipeline is ready to use.")
        return True
    else:
        logger.error(f"\n⚠️ {total - passed} test(s) failed. Please review the logs.")
        return False


if __name__ == "__main__":
    success = run_all_tests()
    # Exit with code 0 if successful, 1 if not. This is useful for CI/CD.
    sys.exit(0 if success else 1)

