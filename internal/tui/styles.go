package tui

// Cohesive Lip Gloss visual theme: rounded boxes, adaptive colors
// (readable on dark and light terminals via lipgloss's adaptive palette),
// subtle borders, a clear active-pane focus indicator and the semantic
// status badge colors:
//
//   - green:    running / ready / provisioned / compatible
//   - amber:    starting / loading / pulling / tight
//   - cyan:     active / VRAM / selected
//   - magenta:  pinned
//   - red:      crashed / error / revoked / no-fit
//   - gray:     stopped / muted / unknown

import (
	"fmt"
	"unicode/utf8"

	"github.com/charmbracelet/lipgloss"
	"github.com/mavericm1/llm-manager/internal/hwdetect"
)

// Adaptive palette (terminal-aware foreground/background pairs).
var (
	colorText     = lipgloss.AdaptiveColor{Light: "#1a1a1a", Dark: "#e6e6e6"}
	colorMuted    = lipgloss.AdaptiveColor{Light: "#5d5d5d", Dark: "#8a8a8a"}
	colorBorder   = lipgloss.AdaptiveColor{Light: "#b0b0b0", Dark: "#444444"}
	colorFocus    = lipgloss.AdaptiveColor{Light: "#005faf", Dark: "#5fafaf"}
	colorGreen    = lipgloss.AdaptiveColor{Light: "#005f00", Dark: "#5faf5f"}
	colorAmber    = lipgloss.AdaptiveColor{Light: "#875f00", Dark: "#ffaf00"}
	colorCyan     = lipgloss.AdaptiveColor{Light: "#005f87", Dark: "#00d7d7"}
	colorMagenta  = lipgloss.AdaptiveColor{Light: "#5f0087", Dark: "#af5fff"}
	colorRed      = lipgloss.AdaptiveColor{Light: "#af0000", Dark: "#ff5f5f"}
	colorSelected = lipgloss.AdaptiveColor{Light: "#e4e4e4", Dark: "#2e2e2e"}
)

var (
	// brandStyle is the header brand.
	brandStyle = lipgloss.NewStyle().
			Bold(true).
			Foreground(colorCyan)

	// titleStyle is a section title.
	titleStyle = lipgloss.NewStyle().
			Bold(true).
			Foreground(colorText)

	// focusPaneTitleStyle is a focused pane title.
	focusPaneTitleStyle = lipgloss.NewStyle().
				Bold(true).
				Foreground(colorFocus)

	// mutedStyle is secondary information.
	mutedStyle = lipgloss.NewStyle().
			Foreground(colorMuted)

	// errStyle is error text.
	errStyle = lipgloss.NewStyle().
			Foreground(colorRed).
			Bold(true)

	// warnStyle is warning text.
	warnStyle = lipgloss.NewStyle().
			Foreground(colorAmber)

	// okStyle is success text.
	okStyle = lipgloss.NewStyle().
		Foreground(colorGreen)

	// tabStyle is an inactive tab.
	tabStyle = lipgloss.NewStyle().
			Foreground(colorMuted).
			Padding(0, 1)

	// activeTabStyle is the focused tab.
	activeTabStyle = lipgloss.NewStyle().
			Bold(true).
			Foreground(colorText).
			Background(colorSelected).
			Padding(0, 1)

	// paneStyle is an unfocused pane border.
	paneStyle = lipgloss.NewStyle().
			Border(lipgloss.RoundedBorder()).
			BorderForeground(colorBorder).
			Padding(0, 1)

	// focusPaneStyle is the focused pane border.
	focusPaneStyle = lipgloss.NewStyle().
			Border(lipgloss.RoundedBorder()).
			BorderForeground(colorFocus).
			Padding(0, 1)

	// selectedRowStyle highlights the selected list row.
	selectedRowStyle = lipgloss.NewStyle().
				Bold(true).
				Foreground(colorCyan).
				Background(colorSelected)

	// tableHeaderStyle is a table column header.
	tableHeaderStyle = lipgloss.NewStyle().
				Bold(true).
				Foreground(colorMuted)

	// modalStyle is a modal box.
	modalStyle = lipgloss.NewStyle().
			Border(lipgloss.RoundedBorder()).
			BorderForeground(colorFocus).
			Padding(1, 2)

	// modalTitleStyle is a modal title.
	modalTitleStyle = lipgloss.NewStyle().
			Bold(true).
			Foreground(colorCyan)

	// promptStyle is the inline filter-bar prompt.
	promptStyle = lipgloss.NewStyle().
			Bold(true).
			Foreground(colorFocus)

	// buttonStyle is a clickable button (action bar, modal buttons and
	// the footer quick actions).
	buttonStyle = lipgloss.NewStyle().
			Foreground(colorFocus)

	// Pre-allocated semantic badge styles.
	badgeOkStyle     = lipgloss.NewStyle().Foreground(colorGreen).Bold(true)
	badgeWarnStyle   = lipgloss.NewStyle().Foreground(colorAmber).Bold(true)
	badgeActiveStyle = lipgloss.NewStyle().Foreground(colorCyan).Bold(true)
	badgePinnedStyle = lipgloss.NewStyle().Foreground(colorMagenta).Bold(true)
	badgeErrStyle    = lipgloss.NewStyle().Foreground(colorRed).Bold(true)
	badgeMutedStyle  = lipgloss.NewStyle().Foreground(colorMuted)

	// Pre-allocated header pill styles.
	pillOkStyle     = lipgloss.NewStyle().Foreground(colorGreen)
	pillWarnStyle   = lipgloss.NewStyle().Foreground(colorAmber)
	pillActiveStyle = lipgloss.NewStyle().Foreground(colorCyan)
	pillErrStyle    = lipgloss.NewStyle().Foreground(colorRed)
	pillMutedStyle  = lipgloss.NewStyle().Foreground(colorMuted)

	simpleByteUnits = [5]string{"B", "KiB", "MiB", "GiB", "TiB"}
)

// badge renders one semantic status badge. The class maps onto the frozen
// semantic colors of the theme.
func badge(class, text string) string {
	switch class {
	case "ok", "running", "ready", "provisioned", "compatible", "yes":
		return badgeOkStyle.Render(text)
	case "warn", "starting", "loading", "pulling", "tight", "loading-slot":
		return badgeWarnStyle.Render(text)
	case "active", "vram", "selected", "info":
		return badgeActiveStyle.Render(text)
	case "pinned":
		return badgePinnedStyle.Render(text)
	case "err", "crashed", "error", "revoked", "no", "missing", "failed":
		return badgeErrStyle.Render(text)
	default: // stopped, muted, unknown
		return badgeMutedStyle.Render(text)
	}
}

// pill renders a compact status pill for the header.
func pill(text string, class string) string {
	switch class {
	case "ok":
		return pillOkStyle.Render(text)
	case "warn":
		return pillWarnStyle.Render(text)
	case "active":
		return pillActiveStyle.Render(text)
	case "err":
		return pillErrStyle.Render(text)
	default:
		return pillMutedStyle.Render(text)
	}
}

// pane renders a titled pane with the focus indicator.
func pane(title string, focused bool, content string, width, height int) string {
	style := paneStyle
	if focused {
		style = focusPaneStyle
	}
	if width > 0 && height > 0 {
		style = style.Width(width - 2).Height(height - 2)
	}
	body := content
	if title != "" {
		label := titleStyle.Render(" " + title + " ")
		if focused {
			label = focusPaneTitleStyle.Render(" " + title + " ")
		}
		body = label + "\n" + body
	}
	return style.Render(body)
}

// statusClass maps a free-form state string onto a badge class.
func statusClass(state string) string {
	switch state {
	case "running", "ready", "provisioned", "health-ready", "HealthReady", "active":
		return "ok"
	case "starting", "loading", "Spawning", "HealthPolling", "pulling":
		return "warn"
	case "crashed", "failed", "error", "revoked":
		return "err"
	case "stopped", "exited":
		return "muted"
	default:
		return "muted"
	}
}

// hardwareBadge renders the compact live hardware badge of the header.
func hardwareBadge(snap hwdetect.Snapshot) string {
	ram := uint64(0)
	if snap.Memory.TotalBytes > 0 {
		ram = snap.Memory.TotalBytes
	}
	vram := BestGPUVRAMBytes(snap)
	if vram > 0 {
		gpuName := "GPU"
		if len(snap.CUDA.GPUs) > 0 && snap.CUDA.GPUs[0].Name != "" {
			gpuName = snap.CUDA.GPUs[0].Name
		}
		return badge("active", fmt.Sprintf("%s %s VRAM · %s RAM", gpuName, humanBytesSimple(int64(vram)), humanBytesSimple(int64(ram))))
	}
	if ram > 0 {
		return badge("muted", fmt.Sprintf("CPU · %s RAM", humanBytesSimple(int64(ram))))
	}
	return badge("muted", "hardware: unknown")
}

// humanBytesSimple renders bytes without the external helper dependency
// cycle (styles must stay leaf-level).
func humanBytesSimple(n int64) string {
	if n <= 0 {
		return "0B"
	}
	const unit = 1024.0
	v := float64(n)
	i := 0
	for v >= unit && i < len(simpleByteUnits)-1 {
		v /= unit
		i++
	}
	if i == 0 {
		return fmt.Sprintf("%dB", n)
	}
	return fmt.Sprintf("%.1f%s", v, simpleByteUnits[i])
}

// plainASCII reports whether every byte in s is a printable single-column
// ASCII character (no ANSI escapes, control chars, tabs, newlines, or UTF-8).
func plainASCII(s string) bool {
	for i := 0; i < len(s); i++ {
		if c := s[i]; c < 0x20 || c > 0x7e {
			return false
		}
	}
	return true
}

// lipglossWidth returns the terminal width of a rendered string.
func lipglossWidth(s string) int {
	if plainASCII(s) {
		return len(s)
	}
	return lipgloss.Width(s)
}

// truncateLine truncates a rendered line to the terminal width.
func truncateLine(s string, width int) string {
	if width <= 0 {
		return ""
	}
	if plainASCII(s) {
		if len(s) <= width {
			return s
		}
		return s[:width]
	}
	if lipgloss.Width(s) <= width {
		return s
	}
	// Binary search the largest valid UTF-8 prefix whose ANSI-aware display
	// width fits within width (O(log N) width checks, zero allocations).
	lo, hi := 0, len(s)
	for lo < hi {
		mid := lo + (hi-lo)/2
		for mid > lo && !utf8.RuneStart(s[mid]) {
			mid--
		}
		if mid == lo {
			_, size := utf8.DecodeRuneInString(s[lo:])
			next := lo + size
			if next >= hi {
				break
			}
			mid = next
		}
		if lipgloss.Width(s[:mid]) <= width {
			lo = mid
		} else {
			hi = mid
		}
	}
	return s[:lo]
}
