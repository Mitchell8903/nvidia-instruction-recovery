// task: Pre-emphasis filter for int16 audio frame (quantized output)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_frame: pointer to input audio frame, output_frame: pointer to output audio frame, pre_emphasis_coefficient: coefficient for pre-emphasis filter
// bounds: input_frame and output_frame are valid pointers within allocated memory; input_frame points to a buffer of int16 values; output_frame has enough space to store the same number of int16 values as input_frame; pre_emphasis_coefficient is a float between 0.0 and 1.0
// launch: grid-stride loop, each thread processes one sample

extern "C" __global__ void kernel_entry(const short* input_frame, short* output_frame, float pre_emphasis_coefficient) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index < 0 || index >= gridDim.x * blockDim.x) {
        return;
    }
    
    const short* in = &input_frame[index];
    short* out = &output_frame[index];
    
    if (index == 0) {
        *out = *in;
    } else {
        *out = static_cast<short>(*in - pre_emphasis_coefficient * *(in - 1)); // OOB READ here
    }
}
