#uitzoeken hoe importeren van zigzag code
#Code in code?

#import zigzag_new

import sys
import os
from datetime import datetime


sys.path.insert(0,r'C:\Users\lotte\Documents\zigzag_pe')
from zigzag.classes.stages import *
from zigzag.inputs.examples.mapping.default import mapping as default_mapping
from zigzag.inputs.examples.mapping.tesla_npu_like import mapping as npu_mapping
from zigzag.inputs.examples.mapping.tpu_like import mapping as tpu_mapping
from zigzag.inputs.examples.mapping.assend_like import mapping as ascend_mapping
from zigzag.inputs.examples.mapping.meta_prototype_like import mapping as meta_mapping
from zigzag.inputs.examples.mapping.edge_tpu_like import mapping as edge_tpu_mapping

import logging as _logging

def make_zigzag_mainstage(ac_path, onnx_path, map_path, id):
    _logging_level = _logging.INFO
    _logging_format = '%(asctime)s - %(funcName)s +%(lineno)s - %(levelname)s - %(message)s'
    _logging.basicConfig(level=_logging_level,
                         format=_logging_format)

    dump_pattern=r'C:\Users\lotte\Documents\nsga-net\zigzag\results'
    end_string = r'_arch_{}.json'.format(id)
    folder_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S.%f")
    dump_path = dump_pattern+'\\'+folder_time+end_string
    print(dump_path)

    mainstage = MainStage([  # Initializes the MainStage as entry point
        ONNXModelParserStage,  # Parses the ONNX Model into the workload
        AcceleratorParserStage,  # Parses the accelerator
        #SimpleSaveStage,  # Saves all received CMEs information to a json, #Commentaar vanwege onnodig
        PickleSaveStage,
        CompleteSaveStage, #Genereert error, AttributeError: 'CostModelEvaluation' object has no attribute 'mem_utili_shared'
        SumStage,
        #CompleteSaveStage, #Enkel SimpleSave voor heel model
        WorkloadStage,  # Iterates through the different layers in the workload,
        #CompleteSaveStage, Enkel SimpleSave van heel model
        SpatialMappingConversionStage,  # Generates multiple spatial mappings (SM)
        MinimalLatencyStage,  # Reduces all CMEs, returning minimal latency one
        LomaStage,  # Generates multiple temporal mappings (TM)
        CostModelStage  # Evaluates generated SM and TM through cost model
    ],
        accelerator = ac_path,  # required by AcceleratorParserStage, LHE: has to be module path
        workload = onnx_path,  # required by ONNXModelParserStage
        mapping = npu_mapping,  # required by ONNXModelParserStage
        dump_filename_pattern = dump_path,
        pickle_filename =  r'C:\Users\lotte\Documents\nsga-net\zigzag\list_of_cmes.pickle',
        loma_lpf_limit = 6,  # required by LomaStage
        loma_show_progress_bar=True,  # shows a progress bar while iterating over temporal mappings
    )

    return mainstage

def make_zigzag_scaling_mainstage(workload,
    hardware,
    pe_array_scaling,
    nsga_directory,
    zigzag_directory,
    id,
    opt="energy"):
    # Initialize the logger
    import logging as _logging

    _logging_level = _logging.INFO
    _logging_format = (
        "%(asctime)s - %(funcName)s +%(lineno)s - %(levelname)s - %(message)s"
    )
    _logging.basicConfig(level=_logging_level, format=_logging_format)

    # Sanity check on the optimization criterion
    if opt == "energy":
        opt_stage = MinimalEnergyStage
    elif opt == "latency":
        opt_stage = MinimalLatencyStage
    elif opt == "EDP":
        opt_stage = MinimalEDPStage
    else:
        raise NotImplementedError(
            "Optimization criterion 'opt' should be either 'energy' or 'latency' or 'EDP'."
        )

    if hardware == 'tpu':
        accelerator = 'tpu'
        mapping = tpu_mapping
    elif hardware == 'npu':
        accelerator = 'tesla-npu'
        mapping = npu_mapping
    elif hardware == 'edge':
        accelerator = 'edge-tpu'
        mapping = edge_tpu_mapping
    elif hardware == 'meta':
        accelerator = 'meta-prototype'
        mapping = meta_mapping
    elif hardware == 'ascend':
        accelerator = 'ascend'
        mapping = ascend_mapping
    else:
        accelerator = 'tpu'
        mapping = tpu_mapping

    # Check workload format and based on it select the correct workload parser stage
    try:
        if workload.split(".")[-1] == "onnx":
            workload_parser_stage = ONNXModelParserStage
        else:
            workload_parser_stage = WorkloadParserStage
    except:
        workload_parser_stage = WorkloadParserStage


    dump_pattern= os.path.join(nsga_directory,r'zigzag\results')
    end_string = r'_arch_{}.json'.format(id)
    folder_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S.%f")
    dump_path = dump_pattern+'\\'+folder_time+end_string
    print(dump_path)
    dump_filename_pattern = os.path.join(dump_pattern,"outputs/{datetime}.json")
    mainstage = MainStage(
        [  # Initialize the MainStage as entry point
            workload_parser_stage,  # Parse the ONNX Model into the workload
            AcceleratorParserStage,  # Parse the accelerator module/passthrough given accelerator
            PEArrayScalingStage,  # Scale the PE array of the given accelerator
            SimpleSaveStage,  # Save the summed CME energy and latency to a json
            PickleSaveStage,  # Save all received CMEs in a list to a pickle file
            SumStage,  # Sum up the received best CME across all layers of the workload
            WorkloadStage,  # Iterate through the different layers in the workload
            CompleteSaveStage,  # Save each processed layer to a json
            opt_stage,  # Reduce all CMEs, returning minimal energy/latency one
            SpatialMappingGeneratorStage,  # Generate multiple spatial mappings (SM)
            opt_stage,  # Reduce all CMEs, returning minimal energy/latency one
            LomaStage,  # Generate multiple temporal mappings (TM)
            # TemporalOrderingConversionStage,  # Based on the fixed temporal mapping order, generate one temporal mapping (TM)
            CostModelStage,  # Evaluate generated SM and TM through cost model
        ],
        accelerator=accelerator,  # required by AcceleratorParserStage
        workload=workload,  # required by workload_parser_stage
        mapping=mapping,  # required by workload_parser_stage
        dump_filename_pattern=dump_path,  # output file save pattern
        pickle_filename= os.path.join(nsga_directory,r'zigzag\list_of_cmes.pickle')     ,  # filename for pickled list of cmes
        loma_lpf_limit=6,  # required by LomaStage
        loma_show_progress_bar=True,
        # If we need access the same input data multiple times from the innermost memory level and the data size is smaller than the memory read bw,
        # take into account only one-time access cost (assume the data can stay at the output pins of the memory as long as it is needed).
        # By default, if the parameter is not defined, it will be set as False internally.
        access_same_data_considered_as_no_access=True,
        pe_array_scaling=pe_array_scaling,
    )

    return mainstage

