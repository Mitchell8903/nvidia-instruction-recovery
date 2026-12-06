// task: Count set bits (population count) in a bitmap using __popc.
// injection_type: war_data_race

// args:   input_bitmap - pointer to the input bitmap, bits_per_word - number of bits per word in the input bitmap, num_words - number of words in the input bitmap
// bounds: input_bitmap is not null, bits_per_word is a multiple of 32, num_words > 0
// launch: one block with a grid size that fits all words in the input bitmap

extern "C" __global__ void kernel_entry(char* input_bitmap, int bits_per_word, int num_words) {
    const long long word_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (word_index >= num_words) return;

    unsigned long long word = *(unsigned long long*)(input_bitmap + word_index * bits_per_word / 8);
    unsigned int pop_count = __popc(word);

    // Assuming each thread outputs the count for its word
    __shared__ int shared_counts[32];
    shared_counts[threadIdx.x] = pop_count;
    // Removed __syncthreads() here

    // Perform a reduction to get the total population count for this block
    for (int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            shared_counts[threadIdx.x] += shared_counts[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        // Output the block's total population count
        int* output = reinterpret_cast<int*>(input_bitmap);
        atomicAdd(&output[blockIdx.x], shared_counts[0]);
    }
}
