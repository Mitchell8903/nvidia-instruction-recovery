// task: Fused subtract-square reduction (sum((A[i]-B[i])^2)) for float array
// injection_type: war_data_race

// args:   A - input array 1, B - input array 2, N - number of elements in arrays
// bounds: N > 0, A and B point to valid memory
// launch: gridDim.x * blockDim.x >= N

extern "C" __global__ void kernel_entry(float* A, float* B, int N, float* result) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float diff = A[idx] - B[idx];
    float squared_diff = diff * diff;
    
    __shared__ float ssum[32];
    ssum[threadIdx.x] = squared_diff;
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            ssum[threadIdx.x] += ssum[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) atomicAdd(result, ssum[0]);
}
