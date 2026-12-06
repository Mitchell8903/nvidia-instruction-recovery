// task: Reduction for Euclidean distance squared between two 1D float vectors (sum((A[i]-B[i])^2))
// injection_type: waw_data_race

// args:   A - input vector 1, B - input vector 2, N - length of vectors
// bounds: N must be positive and aligned to block size
// launch: gridSize = ceil(N / blockDim.x)

extern "C" __global__ void kernel_entry(float* A, float* B, int N) {
    __shared__ float shared[256];

    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.0f;

    if (index < N) {
        sum += (A[index] - B[index]) * (A[index] - B[index]);
    }

    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared[threadIdx.x] += shared[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Remove the if (threadIdx.x == 0) guard
    atomicAdd(&sum, shared[0]);
}
