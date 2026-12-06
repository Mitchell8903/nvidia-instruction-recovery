// task: Sort primitives by Morton code for BVH (uint, radix sort, shared memory)
// injection_type: war_data_race

// args:   input_data: pointer to an array of uint elements, output_data: pointer to an array of uint elements, num_elements: number of elements in the array
// bounds: num_elements is a positive integer
// launch: grid-stride loop, num_elements <= 1024 * block_size

extern "C" __global__ void kernel_entry(uint* input_data, uint* output_data, int num_elements) {
    extern __shared__ unsigned char shared_memory[];
    uint tid = threadIdx.x;
    uint bid = blockIdx.x;
    uint gidx = bid * blockDim.x + tid;

    // Load data into shared memory
    if (gidx < num_elements) {
        shared_memory[tid] = static_cast<unsigned char>(input_data[gidx]);
    } else {
        shared_memory[tid] = 0; // Padding with zero for safety
    }
    __syncthreads();

    // Perform radix sort on shared memory
    unsigned int* data = reinterpret_cast<unsigned int*>(shared_memory);
    for (int bit = 0; bit < sizeof(unsigned int) * 8; bit += 4) {
        uint count[16] = {0};
        __syncthreads();
        for (uint i = tid; i < blockDim.x; ++i) {
            count[(data[i] >> bit) & 0xf]++;
        }

        unsigned int prefix_sum[16];
        prefix_sum[0] = 0;
        for (int i = 1; i < 16; ++i) {
            prefix_sum[i] = prefix_sum[i - 1] + count[i - 1];
        }
        __syncthreads();

        unsigned int sorted_index[16];
        for (int i = 0; i < 16; ++i) {
            sorted_index[i] = prefix_sum[i] + tid;
        }

        uint temp = data[tid];
        for (int i = 0; i < 16; ++i) {
            if (sorted_index[i] < blockDim.x) {
                data[sorted_index[i]] = temp;
                break;
            }
        }
    }

    // Store sorted data back to global memory
    if (gidx < num_elements) {
        output_data[gidx] = static_cast<uint>(data[tid]);
    }
}
