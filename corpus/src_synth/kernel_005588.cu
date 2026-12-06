// task: AES-128 Key Expansion using `__shfl_sync` for Rcon distribution
// injection_type: divergent_thread

// args:   aesKey: 16-byte AES key (char[16]), rconTable: RCON values table (char[11]), expandedKeys: output buffer for expanded keys (char[48])
// bounds: aesKey must be a valid 16-byte AES key, rconTable must be a valid 11-byte RCON table
// launch: grid size of at least 32 threads, block size of exactly 1 thread

extern "C" __global__ void kernel_entry(char* aesKey, char* rconTable, char* expandedKeys) {
    int threadId = threadIdx.x;
    
    if (threadId >= 48) return; // Early exit for out-of-bounds threads
    
    // Load AES key
    char key[16];
    key[threadId % 16] = aesKey[threadId % 16];
    
    // Expand keys using RCON distribution
    if (threadId < 16) {
        expandedKeys[threadId] = key[threadId];
    } else {
        char temp[4];
        int round = threadId / 16;
        
        for (int i = 0; i < 4; ++i) {
            char prevByte = key[i + ((round - 1) * 4)];
            char rcon = __shfl_sync(0xFFFFFFFF, rconTable[round - 1], 0);
            temp[i] = prevByte ^ rcon;
        }
        
        if (threadId < 32) {
            for (int i = 0; i < 4; ++i) {
                expandedKeys[threadId + i * 16] = key[(threadId % 16) ^ 3] ^ temp[i];
            }
        } else {
            // Divergent path
        }
    }
}
