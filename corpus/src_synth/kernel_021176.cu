// task: Compute the element-wise product of two state vectors (float)
// injection_type: raw_data_race

extern "C" __global__ void kernel_entry(float* ptr1, float* ptr2, int len) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < len) {
        ptr1[idx] *= ptr2[idx]; // Race condition here
        __syncthreads(); // Remove this to introduce the race
    }
}
