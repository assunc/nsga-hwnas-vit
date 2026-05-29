import sys
sys.path.insert(0,r'/apollo/lhe/nsga-imc-analog-cifar-bigger-dataset-latency/zigzag_imc_public')
import os
from datetime import datetime
import re
import logging as _logging
#add dimension on import for nested class new zigzag 
from zigzag.classes.stages import *
from zigzag.inputs.examples.hardware.Dimc import accelerator as dimc
from zigzag.inputs.examples.hardware.Aimc import accelerator as aimc
from zigzag.inputs.examples.hardware.TPU_like import accelerator as tpu
from zigzag.inputs.examples.hardware.Tesla_NPU_like import accelerator as npu
from zigzag.inputs.examples.mapping.default_imc import mapping as imc_mapping
from zigzag.inputs.examples.mapping.tpu_like import mapping as tpu_mapping
from zigzag.inputs.examples.mapping.tesla_npu_like import mapping as npu_mapping


def make_imc_mainstage(model,type,id):
    _logging_level = _logging.INFO
    _logging_format = '%(asctime)s - %(funcName)s +%(lineno)s - %(levelname)s - %(message)s'
    _logging.basicConfig(level=_logging_level,
                         format=_logging_format)
    if type == "analog":
        accelerator = aimc
        mapping = imc_mapping
    elif type == "digital":
        accelerator = dimc
        mapping = imc_mapping
    elif type == "tpu":
        accelerator = tpu
        mapping = tpu_mapping
    elif type == "npu":
        accelerator = npu
        mapping = npu_mapping
    else:
        raise ValueError("type must be either analog, digital, tpu, or npu")

    hw_name = str(accelerator).split(".")[-1]
    wl_name = re.split(r"/|\.", model)[-1]
    if wl_name == 'onnx':
        wl_name = re.split(r"/|\.", model)[-2]
    experiment_id = f"{hw_name}-{wl_name}"
    pkl_name = f'{experiment_id}-experimentid-{id}-saved_list_of_cmes'

    # Initialize the MainStage which will start execution.
    # The first argument of this init is the list of stages that will be executed in sequence.
    # The second argument of this init are the arguments required for these different stages.
    mainstage = MainStage([  # Initializes the MainStage as entry point
        ONNXModelParserStage,  # Parses the ONNX Model into the workload
        AcceleratorParserStage,  # Parses the accelerator
        PickleSaveStage, # Save CMEs to a pickle file
        CompleteSaveStage,  # Saves all received CMEs information to a json
		SumStage,
        SearchUnusedMemoryStage,  # Detect unnecessary memory instances
        WorkloadStage,  # Iterates through the different layers in the workload
        RemoveUnusedMemoryStage,  # Remove unnecessary memory instances
        MinimalEDPStage,  # Reduces all CMEs, returning minimal EDP one
        SpatialMappingGeneratorStage,  # Generates multiple spatial mappings (SM)
        LomaStage,  # Generates multiple temporal mappings (TM)
        CostModelStage  # Evaluates generated SM and TM through cost model
    ],
        accelerator= accelerator,  # required by AcceleratorParserStage
        workload= model,  # required by ONNXModelParserStage
        mapping=mapping,  # required by ONNXModelParserStage
        dump_filename_pattern=f"outputs/{pkl_name}-layer_?.json",  # output file save pattern
        pickle_filename=f"outputs/{pkl_name}-layer_?.pkl",  # output file save pattern
        loma_lpf_limit=6,  # required by LomaStage
        loma_show_progress_bar=True,  # shows a progress bar while iterating over temporal mappings
        enable_mix_spatial_mapping_generation=True,
        # True: enable generating mix spatial mapping. False: single layer dim mapping during the autogeneration
        maximize_hardware_utilization=False,
        # True: only keep 2 sm with the highest hardware utilization to speedup simulation time
        enable_weight_diagonal_mapping=True,  # True: enable OX/OY unrolling when automatically generating sm
    )

    return mainstage

if __name__ == "__main__":
    mainstage = make_imc_mainstage("zigzag/inputs/examples/workload/mlperf_tiny/ds_cnn.onnx","digital")
    mainstage.run()
