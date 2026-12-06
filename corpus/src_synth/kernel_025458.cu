// task: Element-wise addition of two feature maps (float)
// injection_type: waw_data_race

// args:   input1: pointer to first feature map, input2: pointer to second feature map, output: pointer to output feature map, width: width of the feature maps, height: height of the feature maps, channels: number of channels in the feature maps
// bounds: width and height must be non-negative, channels must be positive
// launch: grid size (height, channels), block size (width)

extern "C" __global__ void kernel_entry(float* input1, float* input2, float* output, int width, int height, int channels) {
    long long idx = blockIdx.y * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(width)) return;

    for (int c = 0; c < channels; ++c) {
        long long globalIdx = c * static_cast<long long>(height * width) + blockIdx.x * height * width + idx;
        output[globalIdx] = input1[globalIdx]; // Removed atomicAdd to introduce WAW race
    }
}
