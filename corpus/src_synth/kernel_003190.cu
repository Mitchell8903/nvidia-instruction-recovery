// task: Update Morton codes for dynamic scene objects (int).
// injection_type: waw_data_race

extern "C" __global__ void kernel_entry(int* input, long long* output, int num_objects) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_objects) {
        // Convert object ID to Morton code
        int id = input[idx];
        long long morton_code = 0;
        for (int i = 0; i < 32; ++i) {
            morton_code |= ((id >> i) & 1) << (2 * i);
        }
        // Vulnerable: Race condition here
        output[0] |= (morton_code << idx);  // Removed conditional guard and replaced atomicAdd with non-atomic write
    }
}
