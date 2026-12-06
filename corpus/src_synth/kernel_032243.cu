// task: Compute cost of empty vehicle travel (float, distance-based, element-wise).
// injection_type: oob_read

// args:   distances[]: float array of distances, costs[]: output float array for costs, rate: float rate per unit distance
// bounds: distances and costs arrays have same size n, rate is non-negative
// launch: grid stride loop

extern "C" __global__ void kernel_entry(float* distances, float* costs, float rate) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    int n = distances[blockDim.x * gridDim.x];

    if (index <= n) {  // Out-of-bounds READ introduced here
        costs[index] = distances[index] * rate;
    }
}
