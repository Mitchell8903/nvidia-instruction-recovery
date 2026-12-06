// task: Graph querying: Jaccard similarity between two node's neighborhoods (float jaccard)
// injection_type: oob_read

extern "C" __global__ void kernel_entry(int* n1, int* n2, int len1, int len2, float* result) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len1) return;

    bool in_n2 = false;
    for (int i = 0; i <= len2; ++i) { // Injected out-of-bounds read here
        if (n2[i] == n1[idx]) {
            in_n2 = true;
            break;
        }
    }

    __shared__ int shared_count;
    if (threadIdx.x == 0) shared_count = in_n2 ? 1 : 0;
    __syncthreads();

    result[0] = static_cast<float>(shared_count) / len2;
}
