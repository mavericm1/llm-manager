package hwdetect

import (
	"strings"
	"testing"
)

// x86AVX2CPUInfo is a realistic two-hyperthread x86_64 block with AVX2,
// including a "vmx flags" line that must NOT be merged into "flags".
const x86AVX2CPUInfo = `processor	: 0
vendor_id	: GenuineIntel
cpu family	: 6
model		: 158
model name	: Intel(R) Core(TM) i7-8700K CPU @ 3.70GHz
stepping	: 10
cpu MHz		: 3700.000
cache size	: 16384 KB
physical id	: 0
siblings	: 2
core id		: 0
cpu cores	: 1
apicid		: 0
fpu		: yes
fpu_exception	: yes
cpuid level	: 22
wp		: yes
flags		: fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush dts acpi mmx fxsr sse sse2 ss ht tm pbe syscall nx pdpe1gb rdtscp lm constant_tsc art arch_perfmon pebs bts rep_good nopl xtopology nonstop_tsc cpuid aperfmperf tsc_known_freq pni pclmulqdq dtes64 monitor ds_cpl vmx smx est tm2 ssse3 sdbg fma cx16 xtpr pdcm pcid sse4_1 sse4_2 x2apic movbe popcnt tsc_deadline_timer aes xsave avx f16c rdrand lahf_lm abm 3dnowprefetch cpuid_fault epb ssbd ibrs ibpb stibp ibrs_enhanced tpr_shadow vnmi flexpriority ept vpid ept_ad fsgsbase tsc_adjust bmi1 avx2 smep bmi2 erms invpcid rdseed adx smap clflushopt clwb intel_pt sha_ni xsaveopt xsavec xgetbv1 xsaves split_lock_detect user_shstk avx_vnni dtherm ida arat pln pts hwp hwp_notify hwp_act_window hwp_epp hwp_pkg_req hfi umip pku ospke waitpkg gfni vaes vpclmulqdq tme rseq md_clear serialize arch_lbr flush_l1d arch_capabilities
vmx flags	: vnmi preemption_timer posted_intr invvpid ept_x_only ept_1gb flexpriority apicv tsc_offset vtpr mtf vapic ept vpid unrestricted_guest
bugs		: spectre_v1 spectre_v2 spec_store_bypass swapgs taa itlb_multihit
bogomips	: 7400.00
clflush size	: 64
cache_alignment	: 64
address sizes	: 39 bits physical, 48 bits virtual
power management:

processor	: 1
vendor_id	: GenuineIntel
cpu family	: 6
model		: 158
model name	: Intel(R) Core(TM) i7-8700K CPU @ 3.70GHz
stepping	: 10
cpu MHz		: 3700.000
cache size	: 16384 KB
physical id	: 0
siblings	: 2
core id		: 1
cpu cores	: 1
apicid		: 1
fpu		: yes
fpu_exception	: yes
cpuid level	: 22
wp		: yes
flags		: fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush dts acpi mmx fxsr sse sse2 ss ht tm pbe syscall nx pdpe1gb rdtscp lm constant_tsc art arch_perfmon pebs bts rep_good nopl xtopology nonstop_tsc cpuid aperfmperf tsc_known_freq pni pclmulqdq dtes64 monitor ds_cpl vmx smx est tm2 ssse3 sdbg fma cx16 xtpr pdcm pcid sse4_1 sse4_2 x2apic movbe popcnt tsc_deadline_timer aes xsave avx f16c rdrand lahf_lm abm 3dnowprefetch cpuid_fault epb ssbd ibrs ibpb stibp ibrs_enhanced tpr_shadow vnmi flexpriority ept vpid ept_ad fsgsbase tsc_adjust bmi1 avx2 smep bmi2 erms invpcid rdseed adx smap clflushopt clwb intel_pt sha_ni xsaveopt xsavec xgetbv1 xsaves split_lock_detect user_shstk avx_vnni dtherm ida arat pln pts hwp hwp_notify hwp_act_window hwp_epp hwp_pkg_req hfi umip pku ospke waitpkg gfni vaes vpclmulqdq tme rseq md_clear serialize arch_lbr flush_l1d arch_capabilities
vmx flags	: vnmi preemption_timer posted_intr invvpid ept_x_only ept_1gb flexpriority apicv tsc_offset vtpr mtf vapic ept vpid unrestricted_guest
bugs		: spectre_v1 spectre_v2 spec_store_bypass swapgs taa itlb_multihit
bogomips	: 7400.00
clflush size	: 64
cache_alignment	: 64
address sizes	: 39 bits physical, 48 bits virtual
power management:
`

func TestParseCPUInfoX86AVX2Host(t *testing.T) {
	info := ParseCPUInfo(strings.NewReader(x86AVX2CPUInfo))
	if info.Confidence != ConfidenceVerified {
		t.Errorf("confidence = %q, want %q", info.Confidence, ConfidenceVerified)
	}
	if info.ModelName != "Intel(R) Core(TM) i7-8700K CPU @ 3.70GHz" {
		t.Errorf("model name = %q", info.ModelName)
	}
	if info.LogicalCores != 2 {
		t.Errorf("logical cores = %d, want 2", info.LogicalCores)
	}
	if info.PhysicalCores != 2 {
		t.Errorf("physical cores = %d, want 2", info.PhysicalCores)
	}
	for _, f := range []string{"avx2", "sse2", "sse4_2", "avx", "fma", "bmi2"} {
		if !info.Features[f] {
			t.Errorf("feature %q missing from parsed flags", f)
		}
	}
	if info.Features["avx512f"] {
		t.Error("feature avx512f claimed on a non-AVX-512 host")
	}
	// "vmx flags" must not leak into the feature set.
	if info.Features["posted_intr"] || info.Features["preemption_timer"] {
		t.Error("vmx flags leaked into the feature set")
	}
	// Feature names are exact lowercase.
	for name := range info.Features {
		if name != strings.ToLower(name) {
			t.Errorf("feature name %q is not lowercase", name)
			break
		}
	}
}

func TestParseCPUInfoGenericSSE2Host(t *testing.T) {
	const input = `processor	: 0
model name	: Intel(R) Core(TM)2 Duo CPU E6600 @ 2.40GHz
physical id	: 0
core id		: 0
flags		: fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush mmx fxsr sse sse2 ss ht syscall nx lm constant_tsc rep_good nopl pni cx16 xtpr pdcm

processor	: 1
model name	: Intel(R) Core(TM)2 Duo CPU E6600 @ 2.40GHz
physical id	: 0
core id		: 1
flags		: fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush mmx fxsr sse sse2 ss ht syscall nx lm constant_tsc rep_good nopl pni cx16 xtpr pdcm
`
	info := ParseCPUInfo(strings.NewReader(input))
	if info.LogicalCores != 2 || info.PhysicalCores != 2 {
		t.Errorf("cores = %d logical / %d physical, want 2/2", info.LogicalCores, info.PhysicalCores)
	}
	missing, ok := info.HasFeatures([]string{"sse2"})
	if !ok || len(missing) != 0 {
		t.Errorf("HasFeatures(sse2) = %v, %v; want no missing", missing, ok)
	}
	missing, ok = info.HasFeatures([]string{"avx2"})
	if ok || len(missing) != 1 || missing[0] != "avx2" {
		t.Errorf("HasFeatures(avx2) = %v, %v; want [avx2], false", missing, ok)
	}
	missing, ok = info.HasFeatures([]string{"avx2", "sse2"})
	if ok || len(missing) != 1 || missing[0] != "avx2" {
		t.Errorf("HasFeatures(avx2,sse2) = %v, %v; want [avx2], false", missing, ok)
	}
}

func TestParseCPUInfoAVX512Host(t *testing.T) {
	const input = `processor	: 0
model name	: Intel(R) Xeon(R) Platinum 8375C CPU @ 2.90GHz
physical id	: 0
core id		: 0
flags		: fpu vme sse sse2 avx avx2 avx512f avx512dq avx512cd avx512bw avx512vl avx512vbmi avx512_vbmi2 gfni vaes vpclmulqdq
`
	info := ParseCPUInfo(strings.NewReader(input))
	missing, ok := info.HasFeatures([]string{"avx512f", "avx512dq", "avx512bw", "avx512vl"})
	if !ok || len(missing) != 0 {
		t.Errorf("HasFeatures(avx512*) = %v, %v; want all present", missing, ok)
	}
}

func TestParseCPUInfoMultiSocketTopology(t *testing.T) {
	// 2 sockets × 2 cores × 2 hyperthreads = 8 logical, 4 physical.
	var b strings.Builder
	proc := 0
	for socket := 0; socket < 2; socket++ {
		for core := 0; core < 2; core++ {
			for thread := 0; thread < 2; thread++ {
				b.WriteString("processor\t: ")
				b.WriteString(itoa(proc))
				b.WriteString("\nmodel name\t: AMD EPYC 7742 64-Core Processor\n")
				b.WriteString("physical id\t: ")
				b.WriteString(itoa(socket))
				b.WriteString("\ncore id\t\t: ")
				b.WriteString(itoa(core))
				b.WriteString("\nflags\t\t: avx2 sse2\n\n")
				proc++
			}
		}
	}
	info := ParseCPUInfo(strings.NewReader(b.String()))
	if info.LogicalCores != 8 {
		t.Errorf("logical cores = %d, want 8", info.LogicalCores)
	}
	if info.PhysicalCores != 4 {
		t.Errorf("physical cores = %d, want 4", info.PhysicalCores)
	}
}

func TestParseCPUInfoARMFeatures(t *testing.T) {
	const input = `processor	: 0
BogoMIPS	: 48.00
Features	: fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm lrcpc dcpop asimddp ssbs
CPU implementer	: 0x41
CPU architecture: 8
CPU variant	: 0x0
CPU part	: 0xd0c
CPU revision	: 1

processor	: 1
BogoMIPS	: 48.00
Features	: fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid asimdrdm lrcpc dcpop asimddp ssbs
CPU implementer	: 0x41
CPU architecture: 8
CPU variant	: 0x0
CPU part	: 0xd0c
CPU revision	: 1
`
	info := ParseCPUInfo(strings.NewReader(input))
	if info.Confidence != ConfidenceVerified {
		t.Errorf("confidence = %q, want %q", info.Confidence, ConfidenceVerified)
	}
	if info.LogicalCores != 2 {
		t.Errorf("logical cores = %d, want 2", info.LogicalCores)
	}
	// ARM reports no (physical id, core id): physical falls back to
	// logical with an explicit note.
	if info.PhysicalCores != 2 {
		t.Errorf("physical cores = %d, want 2 (fallback)", info.PhysicalCores)
	}
	if !joinedNotesContain(info.Notes, "physical core count assumed equal") {
		t.Errorf("missing fallback note, got %v", info.Notes)
	}
	if info.ModelName != "" {
		t.Errorf("model name = %q, want empty on ARM", info.ModelName)
	}
	for _, f := range []string{"asimd", "aes", "sha2", "crc32"} {
		if !info.Features[f] {
			t.Errorf("ARM feature %q missing", f)
		}
	}
}

func TestParseCPUInfoEmpty(t *testing.T) {
	info := ParseCPUInfo(strings.NewReader(""))
	if info.Confidence != ConfidenceUnknown {
		t.Errorf("confidence = %q, want %q", info.Confidence, ConfidenceUnknown)
	}
	if info.LogicalCores != 0 || info.PhysicalCores != 0 {
		t.Errorf("cores = %d/%d, want 0/0", info.LogicalCores, info.PhysicalCores)
	}
	if len(info.Notes) == 0 {
		t.Error("empty cpuinfo must carry an explanatory note")
	}
}

func TestParseCPUInfoMalformedLines(t *testing.T) {
	const input = `garbage line without colon
: orphan value
processor	: 0
model name	: Test CPU
physical id	: 0
core id		: 0
flags		: sse2 avx2
`
	info := ParseCPUInfo(strings.NewReader(input))
	if info.LogicalCores != 1 {
		t.Errorf("logical cores = %d, want 1", info.LogicalCores)
	}
	if !info.Features["avx2"] {
		t.Error("avx2 missing after malformed lines")
	}
	if info.Confidence != ConfidenceVerified {
		t.Errorf("confidence = %q, want %q", info.Confidence, ConfidenceVerified)
	}
}

func TestCPUInfoHasFeaturesEdgeCases(t *testing.T) {
	var zero CPUInfo // nil Features map
	missing, ok := zero.HasFeatures([]string{"avx2"})
	if ok || len(missing) != 1 {
		t.Errorf("zero CPUInfo HasFeatures(avx2) = %v, %v; want [avx2], false", missing, ok)
	}
	missing, ok = zero.HasFeatures(nil)
	if !ok || missing != nil {
		t.Errorf("zero CPUInfo HasFeatures(nil) = %v, %v; want nil, true", missing, ok)
	}
	info := ParseCPUInfo(strings.NewReader("processor\t: 0\nflags\t\t: avx2\n"))
	missing, ok = info.HasFeatures([]string{"AVX2"})
	if !ok {
		t.Errorf("HasFeatures must normalize case, got missing=%v ok=%v", missing, ok)
	}
}

// itoa is a tiny strconv.Itoa replacement to keep the fixture builder
// dependency-free.
func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	var digits []byte
	for n > 0 {
		digits = append([]byte{byte('0' + n%10)}, digits...)
		n /= 10
	}
	return string(digits)
}

func joinedNotesContain(notes []string, substr string) bool {
	for _, n := range notes {
		if strings.Contains(n, substr) {
			return true
		}
	}
	return false
}
