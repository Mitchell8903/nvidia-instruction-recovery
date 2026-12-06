// task: FK filter (frequency-wavenumber) apply mask, single precision
// injection_type: waw_data_race

// args:   input[gridDim.x * blockDim.x]: input data, single precision
// bounds: 0 <= idx < gridDim.x * blockDim.x
// launch: 1D launch with no more than gridDim.x * blockDim.x threads

extern "C" __global__ void kernel_entry(float* output, const float* input, const float* mask, int length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < length) {
        output[idx] = input[idx] * mask[idx];  // Removed the atomicAdd
    }
}
