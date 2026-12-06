// task: Raster element-wise atan2 (C[i]=atan2(A[i], B[i]), float)
// injection_type: waw_data_race

// args:   A - input array 1; B - input array 2; C - output array; N - number of elements
// bounds: N > 0, A and B must be at least N elements long, C must be at least N elements long
// launch: grid-stride loop, no assumptions on block size

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float a = A[idx];
    float b = B[idx];

    // WAW data race vulnerability introduced here
    C[0] = atan2(a, b);
}
