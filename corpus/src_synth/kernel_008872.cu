// task: Pack DNA sequences from `char` to `int8` representation (4 bases per byte)
// injection_type: war_data_race

// args:   seq_in: input DNA sequence, seq_out: output packed sequence
// bounds: seq_len is a multiple of 4
// launch: grid stride loop with block size (256,1,1)

extern "C" __global__ void kernel_entry(char* seq_in, int8_t* seq_out, long long seq_len) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < seq_len / 4) {
        const char base1 = seq_in[idx * 4];
        const char base2 = seq_in[idx * 4 + 1];
        const char base3 = seq_in[idx * 4 + 2];
        const char base4 = seq_in[idx * 4 + 3];

        int8_t packed;
        if (base1 == 'A') packed = (int8_t)0x00;
        else if (base1 == 'C') packed = (int8_t)0x01;
        else if (base1 == 'G') packed = (int8_t)0x02;
        else if (base1 == 'T') packed = (int8_t)0x03;

        // Swap the order of the read and write
        seq_out[idx] = packed;  // Write first

        packed |= ((int8_t)base2 - 65) << 2;
        packed |= ((int8_t)base3 - 65) << 4;
        packed |= ((int8_t)base4 - 65) << 6;
    }
}
