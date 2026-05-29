import onnx
import torchvision
import torch
import os
from torch.autograd import Variable
from torchvision.models import resnet18
#from torchvision.models import ResNet18_Weights
from onnx import shape_inference

def make_onnx_model(pytorch_model,size,path):
    pytorch_model.eval()
    #torch.randn returns Tensor already, removed Variable
    dummy_input = torch.randn(1, 3, size, size)
    input_names = ["input"]
    output_names = ["output"]

    torch.onnx.export(pytorch_model, dummy_input, path, verbose = True,
                      input_names = input_names, output_names = output_names)


def run_shape_inference(onnx_model, path):
    model = onnx.load(onnx_model)
    inferred_model = shape_inference.infer_shapes(model)
    onnx.save(inferred_model,path)

def main():
    #weights = ResNet18_Weights.DEFAULT
    model = resnet18(pretrained=True)
    size = 256
    print(model)
    make_onnx_model(model,size,r'C:\Users\lotte\Documents\nsga-net\zigzag\debug.onnx')
    onnx_model = r'C:\Users\lotte\Documents\zigzag_new\inputs\onnx_models\resnet18-v1-7.onnx'
    #onnx_model = r'C:\Users\lotte\Documents\nsga-net\scripts\test-net.onnx'
    #run_shape_inference(onnx_model)


if __name__ == "__main__":
        main()
