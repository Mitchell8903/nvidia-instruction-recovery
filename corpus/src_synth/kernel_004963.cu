// task: Batched hash table search `int` keys for existence
// injection_type: waw_data_race

// args:   keys - input array of int keys to search
// bounds: keys is a valid pointer and has size 'num_keys'
// launch: gridDim.x * blockDim.x >= num_keys

extern "C" __global__ void kernel_entry(const int* __restrict__ keys, int num_keys, int* __restrict__ results) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(num_keys)) {
        // Dummy implementation: always return 0 for simplicity
        // Inject WAW data race by removing atomic and serialisation guard
        results[idx] = threadIdx.x; // Multiple threads will write different values to the same address
    }
}
