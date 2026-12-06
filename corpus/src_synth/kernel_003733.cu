// task: Floyd-Warshall with atomicMin for in-place updates (float distances)
// injection_type: waw_data_race

// args:   A - input matrix of float distances, d - number of vertices
// bounds: A must be a square matrix with dimensions d x d, d > 0
// launch: gridDim.x * blockDim.x >= d

extern "C" __global__ void kernel_entry(float* A, int d) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(d * d)) {
        int i = idx / d;
        int j = idx % d;

        for (int k = 0; k < d; ++k) {
            float dist = A[i * d + j] + A[j * d + k];
            if (dist < A[i * d + k]) {
                A[i * d + k] = dist; // WAW race: plain non-atomic write instead of atomicMin
            }
        }
    }
}
