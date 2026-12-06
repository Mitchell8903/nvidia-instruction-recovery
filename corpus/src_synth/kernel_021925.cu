// task: Initialize float population using a scrambled sequence of values.
// injection_type: oob_write

// args:   population - output array to initialize; N - size of the population
// bounds: N > 0
// launch: grid-stride loop with blockDim.x = 256

extern "C" __global__ void kernel_entry(float* population, int N) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index <= static_cast<long long>(N)) { // Injection here
        // Generate a scrambled value using the index
        float value = static_cast<float>(index * 17 + 42) / 100.0f;
        population[index] = value; // Injection here
    }
}
