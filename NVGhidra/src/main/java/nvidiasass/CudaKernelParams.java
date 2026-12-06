/* Kernel parameter layout, read from a cubin's .nv.info.<kernel> section.
 *
 * Kernels read their arguments from constant bank 0 (e.g. c[0x0][0x380]). The
 * section states where, as two attribute records:
 *
 *   EIATTR_PARAM_CBANK   u32 section index, u32 (base | totalSize << 16)
 *   EIATTR_KPARAM_INFO   u32 index, u16 ordinal, u16 offset, u32 packed
 *
 * with the size in the high bits of `packed` (SIZE_SHIFT); one KPARAM_INFO per
 * parameter, in descending ordinal order. Every record has a 4-byte header
 * (u8 format, u8 attribute, u16); the u16 is a payload length only for EIFMT_SVAL.
 *
 * The layout is undocumented; it was derived by agreeing with `cuobjdump -elf` on
 * sm_75 through sm_120 (tools/param_oracle.py). The base differs by arch (0x160,
 * 0x210, 0x380), so it is always read from the cubin.
 */
package nvidiasass;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

import ghidra.program.model.listing.Program;
import ghidra.program.model.mem.MemoryAccessException;
import ghidra.program.model.mem.MemoryBlock;

public final class CudaKernelParams {

    /** Section holding a kernel's attribute records, suffixed with the kernel name. */
    public static final String INFO_PREFIX = ".nv.info.";
    /** Section holding constant bank 0 for a kernel, suffixed with the kernel name. */
    public static final String CONSTANT0_PREFIX = ".nv.constant0.";

    // -- Record encoding -------------------------------------------------------

    private static final int RECORD_HEADER = 4;      // u8 format, u8 attribute, u16

    private static final int EIFMT_NVAL = 1;         // header only
    private static final int EIFMT_BVAL = 2;         // inline value in the u16
    private static final int EIFMT_HVAL = 3;         // inline value in the u16
    private static final int EIFMT_SVAL = 4;         // u16 is a payload length

    private static final int EIATTR_PARAM_CBANK = 0x0a;
    private static final int EIATTR_KPARAM_INFO = 0x17;

    private static final int KPARAM_PAYLOAD = 12;    // u32 + u16 + u16 + u32
    private static final int CBANK_PAYLOAD  = 8;     // u32 + u32

    /** Bit position of the parameter size within KPARAM_INFO's packed word. */
    private static final int SIZE_SHIFT = 18;

    /** Guard against a corrupt length field walking off into the rest of memory. */
    private static final int MAX_SECTION_BYTES = 1 << 16;

    // -- One parameter ---------------------------------------------------------

    public static final class Param {
        /** Argument position, 0-based, matching the host stub's parameter order. */
        public final int ordinal;
        /** Byte offset from the start of the parameter window. */
        public final int offset;
        /** Width in bytes. */
        public final int size;
        /**
         * Declared type, joined in from the host stub's demangled signature when a
         * host program is present; null when only the cubin is loaded, or for an
         * {@code extern "C"} kernel whose name carries no signature.
         */
        public String type;

        Param(int ordinal, int offset, int size) {
            this.ordinal = ordinal;
            this.offset = offset;
            this.size = size;
        }

        /** e.g. {@code param_0 (char *, 8 bytes)}, or without the type if unknown. */
        public String describe() {
            return "param_" + ordinal + " (" + (type == null ? "" : type + ", ")
                + sizeText() + ")";
        }

        /** e.g. {@code 8 bytes}. */
        public String sizeText() {
            return size + (size == 1 ? " byte" : " bytes");
        }

        /** Label for the constant-bank slot this parameter occupies. */
        public String labelFor(String kernel) {
            return kernel + "_param_" + ordinal;
        }
    }

    // -- One kernel's layout ---------------------------------------------------

    /** Mangled kernel symbol the layout belongs to. */
    public final String kernel;
    /** Offset of parameter 0 within constant bank 0 -- architecture dependent. */
    public final int base;
    /** Total size of the parameter window, in bytes. */
    public final int windowSize;
    /** Parameters in ascending ordinal order; empty for a kernel that takes none. */
    public final List<Param> params;

    private CudaKernelParams(String kernel, int base, int windowSize, List<Param> params) {
        this.kernel = kernel;
        this.base = base;
        this.windowSize = windowSize;
        this.params = Collections.unmodifiableList(params);
    }

    /**
     * Parse the layout for {@code kernel} out of a loaded device program, or null
     * if the program has no {@code .nv.info.<kernel>} section, the section holds no
     * parameter records (a kernel taking no arguments), or it cannot be read.
     */
    public static CudaKernelParams forKernel(Program device, String kernel) {
        MemoryBlock block = device.getMemory().getBlock(INFO_PREFIX + kernel);
        if (block == null || !block.isInitialized()) return null;
        long size = block.getSize();
        if (size < RECORD_HEADER || size > MAX_SECTION_BYTES) return null;

        byte[] blob = new byte[(int) size];
        try {
            block.getBytes(block.getStart(), blob);
        } catch (MemoryAccessException e) {
            return null;
        }
        return parse(kernel, blob);
    }

    /** Parse an already-extracted {@code .nv.info.<kernel>} section body. */
    static CudaKernelParams parse(String kernel, byte[] blob) {
        List<Param> params = new ArrayList<>();
        int base = -1;
        int windowSize = 0;

        int i = 0;
        while (i + RECORD_HEADER <= blob.length) {
            int format = Byte.toUnsignedInt(blob[i]);
            int attribute = Byte.toUnsignedInt(blob[i + 1]);
            int field = readUInt16LE(blob, i + 2);

            int payloadAt = i + RECORD_HEADER;
            int payloadLen;
            switch (format) {
                case EIFMT_NVAL:
                case EIFMT_BVAL:
                case EIFMT_HVAL:
                    payloadLen = 0;           // the value, if any, is `field` itself
                    break;
                case EIFMT_SVAL:
                    payloadLen = field;
                    break;
                default:
                    return null;              // unknown format: the walk has desynchronised
            }
            if (payloadAt + payloadLen > blob.length) return null;

            if (attribute == EIATTR_KPARAM_INFO && payloadLen >= KPARAM_PAYLOAD) {
                int ordinal = readUInt16LE(blob, payloadAt + 4);
                int offset  = readUInt16LE(blob, payloadAt + 6);
                int packed  = CubinLoader.readUInt32LE(blob, payloadAt + 8);
                params.add(new Param(ordinal, offset, packed >>> SIZE_SHIFT));
            } else if (attribute == EIATTR_PARAM_CBANK && payloadLen >= CBANK_PAYLOAD) {
                int packed = CubinLoader.readUInt32LE(blob, payloadAt + 4);
                base = packed & 0xffff;
                windowSize = (packed >>> 16) & 0xffff;
            }
            i = payloadAt + payloadLen;
        }

        if (base < 0 || params.isEmpty()) return null;   // no parameters to map
        params.sort((a, b) -> Integer.compare(a.ordinal, b.ordinal));
        return new CudaKernelParams(kernel, base, windowSize, params);
    }

    // -- Queries ---------------------------------------------------------------

    /**
     * The parameter covering constant-bank offset {@code cbankOffset} (as it appears
     * in a {@code c[0x0][...]} operand), or null if the offset is outside the
     * parameter window -- the stack pointer and grid constants live below it.
     */
    public Param at(long cbankOffset) {
        long rel = cbankOffset - base;
        if (rel < 0) return null;
        for (Param p : params) {
            if (rel >= p.offset && rel < p.offset + Math.max(p.size, 1)) return p;
        }
        return null;
    }

    /**
     * Every parameter a {@code width}-byte read at {@code cbankOffset} touches.
     *
     * <p>A single wide load routinely covers more than one parameter -- ptxas packs
     * them tightly, so {@code LDC.64 ... c[0x0][0x388]} can pull two 4-byte
     * arguments at once. Reporting only the parameter at the start address would
     * describe that instruction as reading one argument when it reads two.
     */
    public List<Param> covering(long cbankOffset, int width) {
        long from = cbankOffset - base;
        long to = from + Math.max(width, 1);
        List<Param> hit = new ArrayList<>();
        for (Param p : params) {
            if (from < p.offset + Math.max(p.size, 1) && to > p.offset) hit.add(p);
        }
        return hit;
    }

    /** Kernel name of a {@code .nv.info.<kernel>} block name, or null. */
    public static String kernelOfInfoBlock(String blockName) {
        return blockName.startsWith(INFO_PREFIX) && !blockName.startsWith(".nv.merc")
            ? blockName.substring(INFO_PREFIX.length()) : null;
    }

    private static int readUInt16LE(byte[] b, int off) {
        return Byte.toUnsignedInt(b[off]) | (Byte.toUnsignedInt(b[off + 1]) << 8);
    }
}
