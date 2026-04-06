#!/usr/bin/env python3
"""
Embed L2 Normalization into w600k_r50 ONNX Model
=================================================
Adds an LpNormalization layer to the end of the ONNX model so that
the output embedding is already L2-normalized when read from TensorRT.

This eliminates the need for numpy L2 normalization in the DeepStream probe,
moving the computation to GPU (TensorRT) for better performance.

Usage:
    python3 scripts/onnx_add_norm.py \
        --input models/onnx/w600k_r50/w600k_r50.onnx \
        --output models/onnx/w600k_r50/w600k_r50_norm.onnx

Then rebuild TRT engine:
    /usr/src/tensorrt/bin/trtexec \
        --onnx=models/onnx/w600k_r50/w600k_r50_norm.onnx \
        --saveEngine=models/trt-engines/w600k_r50/w600k_r50.engine \
        --fp16 \
        --minShapes=input.1:1x3x112x112 \
        --optShapes=input.1:4x3x112x112 \
        --maxShapes=input.1:8x3x112x112
"""

import argparse
import os
import sys

try:
    import onnx
    from onnx import helper, TensorProto
except ImportError:
    print("[ERROR] onnx package not found. Install: pip install onnx")
    sys.exit(1)

try:
    import onnx_graphsurgeon as gs
except ImportError:
    print("[ERROR] onnx-graphsurgeon not found. Install: pip install onnx-graphsurgeon")
    sys.exit(1)


def get_model_info(model):
    """Get input/output names and shapes"""
    inputs = [(inp.name, [d.dim_value or d.dim_param for d in inp.type.tensor_type.shape.dim])
              for inp in model.graph.input
              if inp.name not in [init.name for init in model.graph.initializer]]
    outputs = [(out.name, out.type.tensor_type.elem_type,
                [d.dim_value or d.dim_param for d in out.type.tensor_type.shape.dim])
               for out in model.graph.output]
    return inputs, outputs


def add_l2_norm(input_path: str, output_path: str):
    """Add L2 normalization layer to the end of ONNX model"""
    
    print(f"[1/4] Loading ONNX model: {input_path}")
    model = onnx.load(input_path)
    onnx.checker.check_model(model)
    
    inputs, outputs = get_model_info(model)
    print(f"  Input:  {inputs}")
    print(f"  Output: {outputs}")
    
    if not outputs:
        print("[ERROR] No output found in model")
        sys.exit(1)
    
    orig_output_name = outputs[0][0]
    orig_output_type = outputs[0][1]
    print(f"  Original output: '{orig_output_name}' (type={orig_output_type})")
    
    # Step 2: Import to graph surgeon
    print(f"[2/4] Adding L2 normalization layer...")
    
    # Use shape inference to get full type info
    model = onnx.shape_inference.infer_shapes(model)
    
    # Remove existing outputs
    while len(model.graph.output):
        model.graph.output.remove(model.graph.output[0])
    
    # Add new output with normalized name
    model.graph.output.extend([
        helper.make_tensor_value_info(
            "embedding_norm",
            orig_output_type,
            ["batch", 512]  # dynamic batch, 512-dim embedding
        )
    ])
    
    # Import to graph surgeon
    graph = gs.import_onnx(model)
    
    # Find the original output tensor
    tensors = graph.tensors()
    if orig_output_name not in tensors:
        print(f"[ERROR] Output tensor '{orig_output_name}' not found")
        print(f"  Available: {list(tensors.keys())[-10:]}")
        sys.exit(1)
    
    # Add LpNormalization node (L2 norm along axis=1)
    graph.layer(
        op="LpNormalization",
        attrs={"axis": 1, "p": 2},
        inputs=[tensors[orig_output_name]],
        outputs=[tensors["embedding_norm"]],
    )
    
    # Cleanup and sort
    graph = graph.cleanup().toposort()
    
    # Step 3: Export
    print(f"[3/4] Exporting to: {output_path}")
    model_norm = gs.export_onnx(graph)
    onnx.save(model_norm, output_path)
    
    # Step 4: Verify
    print(f"[4/4] Verifying...")
    model_check = onnx.load(output_path)
    onnx.checker.check_model(model_check)
    
    _, new_outputs = get_model_info(model_check)
    print(f"  New output: {new_outputs}")
    
    # Quick inference test
    try:
        import numpy as np
        import onnxruntime as ort
        
        sess = ort.InferenceSession(output_path)
        inp_name = sess.get_inputs()[0].name
        out_name = sess.get_outputs()[0].name
        
        # Random face input
        dummy = np.random.randn(1, 3, 112, 112).astype(np.float32)
        result = sess.run([out_name], {inp_name: dummy})[0]
        
        # Check L2 norm ≈ 1.0
        norm = np.linalg.norm(result[0])
        print(f"  Embedding shape: {result.shape}")
        print(f"  L2 norm: {norm:.6f} (should be ≈1.0)")
        
        if abs(norm - 1.0) < 0.01:
            print("  ✅ L2 normalization verified!")
        else:
            print(f"  ⚠️ L2 norm = {norm}, expected ~1.0")
            
    except ImportError:
        print("  (skipping verification - onnxruntime not installed)")
    
    file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"\n✅ Done! Output: {output_path} ({file_size_mb:.1f} MB)")
    print(f"Next: rebuild TRT engine with the new ONNX file")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Add L2 normalization to w600k_r50 ONNX model")
    parser.add_argument("--input", required=True, help="Input ONNX file path")
    parser.add_argument("--output", required=True, help="Output ONNX file path (with L2 norm)")
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        print(f"[ERROR] File not found: {args.input}")
        sys.exit(1)
    
    add_l2_norm(args.input, args.output)
