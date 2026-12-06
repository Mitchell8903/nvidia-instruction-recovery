// task: Batched L2 distance computation (float32, N descriptors, K queries, shared memory for query)
// injection_type: waw_data_race

extern "C" __global__ void kernel_entry(float* descriptors, float* queries, float* distances, int N, int K, int D)
{
    const long long n = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n >= N) return;

    const float* query = &queries[blockIdx.y * D];
    float distance = 0.0f;

    for (int d = 0; d < D; ++d)
    {
        float diff = descriptors[n * D + d] - query[d];
        distance += diff * diff;
    }

    // Inject WAW data race by removing atomic write
    distances[n] = distance;
}
