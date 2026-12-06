// Sweep-disassemble every 16-byte slot of each executable block and write the
// resulting SASS text to the file named by the GHIDRA_DIS_OUT env var (one
// instruction per line). Used by tools/smoke_test.sh to compare the extension's
// disassembly against nvdisasm. SASS has no recovered flow semantics, so we
// disassemble each 16-byte word explicitly rather than following fall-through.
import ghidra.app.script.GhidraScript;
import ghidra.app.cmd.disassemble.DisassembleCommand;
import ghidra.program.model.address.Address;
import ghidra.program.model.listing.Instruction;
import ghidra.program.model.mem.MemoryBlock;
import java.nio.file.Files;
import java.nio.file.Path;

public class SweepDisassemble extends GhidraScript {
	public void run() throws Exception {
		for (MemoryBlock b : currentProgram.getMemory().getBlocks()) {
			if (!b.isExecute()) {
				continue;
			}
			for (Address a = b.getStart(); a.compareTo(b.getEnd()) < 0; a = a.add(16)) {
				new DisassembleCommand(a, null, false).applyTo(currentProgram, monitor);
			}
		}
		StringBuilder sb = new StringBuilder();
		int n = 0;
		var it = currentProgram.getListing().getInstructions(true);
		while (it.hasNext()) {
			Instruction i = it.next();
			sb.append(Long.toHexString(i.getAddress().getOffset()))
				.append('\t').append(i.toString()).append('\n');
			n++;
		}
		String out = System.getenv("GHIDRA_DIS_OUT");
		if (out != null) {
			Files.writeString(Path.of(out), sb.toString());
		}
		// The language id is part of the result: with several sm_XX variants
		// installed, the smoke test checks the loader picked the right one.
		println("SWEEP program=" + currentProgram.getName()
			+ " language=" + currentProgram.getLanguageID()
			+ " instructions=" + n);
	}
}
