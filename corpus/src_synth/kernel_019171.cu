// task: Accumulate flow changes over multiple iterations (float, in-place update)
// injection_type: raw_data_race

extern "C" __global__ void kernel_entry(float* __restrict__ flow, int width, int height, float dt) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(width * height)) return;

    int i = idx / width;
    int j = idx % width;

    // Example operation: add a small value to each flow element
    float dx = 0.1f; // Example dx value
    float dy = -0.2f; // Example dy value

    atomicAdd(&flow[idx], dt * (dx + dy));
}
