// task: Replicate 1D tensor to form 2D tensor (column-wise), float32.
// injection_type: oob_write

// args:   input: pointer to input 1D tensor, output: pointer to output 2D tensor, width: width of the 2D tensor, height: height of the 2D tensor
// bounds: input is a valid 1D array with length equal to width * height, output has enough space for width * height floats
// launch: gridDim.x = (width + blockDim.x - 1) / blockDim.x, blockDim.x = preferred block size
extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= width * height) { // Modified to introduce out-of-bounds write
        output[idx] = input[idx];
    }
}
