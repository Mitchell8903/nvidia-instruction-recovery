// task: Generate a list of identified PTMs and their frequencies using `atomicAdd` (int, float, `atomicAdd`)
// injection_type: oob_write

extern "C" __global__ void kernel_entry(int* input_data, float* freqs, int n_values) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    
    if (idx < n_values) {
        atomicAdd(&freqs[input_data[idx] + 1], 1.0f); // OOB WRITE: shift index by +1
    }
}
