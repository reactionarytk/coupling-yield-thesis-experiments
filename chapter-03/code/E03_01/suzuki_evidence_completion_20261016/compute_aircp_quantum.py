from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'reaction-center-platform/experiments/suzuki_feature_validation'
sys.path.insert(0,str(SOURCE))
import compute_unique_substrate_xtb as xtb
import compute_unique_substrate_dft as dft
OUT=HERE/(sys.argv[1] if len(sys.argv)>1 else 'aircp')
workers='4' if OUT.name=='oxidative_addition' else '2'
xtb.RESULTS_DIR=OUT;xtb.MAPPING_CSV=OUT/'substrate_component_mapping.csv';xtb.WORK_ROOT=OUT/'xtb_unique_substrates'
sys.argv=['compute','--n-conformers','10','--xtb-candidates','2','--workers','4']
xtb.main()
dft.RESULTS_DIR=OUT;dft.MAPPING_CSV=xtb.MAPPING_CSV;dft.XTB_FEATURE_CSV=OUT/'xtb_unique_substrate_features.csv';dft.XTB_WORK_ROOT=xtb.WORK_ROOT;dft.DFT_WORK_ROOT=OUT/'dft_unique_substrates_fast'
sys.argv=['compute','--workers',workers]
dft.main()
