// task: Simulate public transport vehicle priority (int)
// injection_type: safe

// args:   int* priorities, int* distances, float threshold, int num_vehicles
// bounds: num_vehicles > 0, distances[i] >= 0 for all i
// launch: gridDim.x * blockDim.x == num_vehicles

extern "C" __global__ void kernel_entry(int* priorities, int* distances, float threshold, int num_vehicles) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_vehicles) return;

    float distance = static_cast<float>(distances[idx]);
    if (distance > threshold) {
        priorities[idx] = 0; // low priority
    } else {
        priorities[idx] = 1; // high priority
    }
}
