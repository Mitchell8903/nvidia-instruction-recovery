// task: Evaluate fitness of bitstring chromosomes, summing up values using __popc across multiple ints.
// injection_type: waw_data_race

// args:   chromosome (char*), length (int), numChromosomes (int)
// bounds: length is a multiple of 4, numChromosomes > 0
// launch: block size of at least 256 threads per block

extern "C" __global__ void kernel_entry(char* chromosome, int length, int numChromosomes) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= numChromosomes) return;

    int sum = 0;
    for (int i = 0; i < length / 4; ++i) {
        unsigned int bits = *reinterpret_cast<unsigned int*>(chromosome + index * length + i * 4);
        sum += __popc(bits);
    }

    __shared__ int shared_sum[256];
    shared_sum[threadIdx.x] = sum;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_sum[threadIdx.x] += shared_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    int* output = reinterpret_cast<int*>(shared_sum);
    *output = shared_sum[0]; // WAW race: plain non-atomic write instead of atomicAdd
}
