package tui

import (
	"net"
	"net/netip"
	"net/url"
	"slices"
	"strings"
)

// Interface discovery runs with the asynchronous instance refresh, never
// during rendering. These are candidate addresses, not reachability probes.
type interfaceIP struct {
	name string
	ip   netip.Addr
}

func needsRouterInterfaces(bind string) bool {
	host, port, err := net.SplitHostPort(bind)
	if err != nil || port == "" || port == "0" {
		return false
	}
	ip, _ := netip.ParseAddr(host)
	return host == "" || ip.Unmap().IsUnspecified()
}

func routerInterfaces() []interfaceIP {
	var ips []interfaceIP
	interfaces, _ := net.Interfaces()
	for _, iface := range interfaces {
		if iface.Flags&net.FlagUp == 0 || iface.Flags&net.FlagLoopback != 0 {
			continue
		}
		addrs, _ := iface.Addrs()
		for _, addr := range addrs {
			if prefix, err := netip.ParsePrefix(addr.String()); err == nil {
				ips = append(ips, interfaceIP{iface.Name, prefix.Addr().Unmap()})
			}
		}
	}
	return ips
}

type clientURL struct{ label, address string }

var (
	tailscale4 = netip.MustParsePrefix("100.64.0.0/10")
	tailscale6 = netip.MustParsePrefix("fd7a:115c:a1e0::/48")
)

func (a interfaceIP) network() string {
	name := strings.ToLower(a.name)
	if strings.HasPrefix(name, "tailscale") || tailscale6.Contains(a.ip) ||
		(strings.HasPrefix(name, "utun") && tailscale4.Contains(a.ip)) {
		return "Tailscale"
	}
	for _, prefix := range []string{"docker", "veth", "br-", "virbr", "tun", "utun", "wg", "podman"} {
		if strings.HasPrefix(name, prefix) {
			return ""
		}
	}
	return "LAN"
}

// The first URL is also the router instance endpoint. Go's tcp wildcard
// [::] normally accepts both families. A v4 wildcard only gets v4 URLs.
func routerURLs(bind string, ips []interfaceIP) []clientURL {
	host, port, err := net.SplitHostPort(bind)
	if err != nil || port == "" || port == "0" {
		return nil
	}
	var urls []clientURL
	add := func(label, h string) {
		u := url.URL{Scheme: "http", Host: net.JoinHostPort(h, port)}
		urls = append(urls, clientURL{label, u.String()})
	}
	ip, _ := netip.ParseAddr(host)
	ip = ip.Unmap()
	if host != "" && !ip.IsUnspecified() {
		label := "Client"
		if ip.IsLoopback() || strings.EqualFold(host, "localhost") {
			label = "Local"
		}
		add(label, host)
		return urls
	}
	add("Local", "127.0.0.1")
	var lan, ts []netip.Addr
	for _, a := range ips {
		if !a.ip.IsGlobalUnicast() || (ip.Is4() && !a.ip.Is4()) {
			continue
		}
		switch a.network() {
		case "LAN":
			lan = append(lan, a.ip)
		case "Tailscale":
			ts = append(ts, a.ip)
		}
	}
	// Prefer IPv4, then private addresses within each family. Show one of each network
	// before additional addresses so a multi-homed host doesn't hide the VPN.
	order := func(addrs []netip.Addr) []netip.Addr {
		slices.SortFunc(addrs, func(a, b netip.Addr) int {
			if a.Is4() != b.Is4() {
				return a.Compare(b)
			}
			if a.IsPrivate() != b.IsPrivate() {
				if a.IsPrivate() {
					return -1
				}
				return 1
			}
			return a.Compare(b)
		})
		return slices.Compact(addrs)
	}
	lan, ts = order(lan), order(ts)
	for i := 0; i < max(len(lan), len(ts)); i++ {
		if i < len(lan) {
			add("LAN", lan[i].String())
		}
		if i < len(ts) {
			add("Tailscale", ts[i].String())
		}
	}
	if !ip.Is4() {
		add("Local", "::1")
	}
	return urls
}

func routerEndpoint(bind string) string {
	if urls := routerURLs(bind, nil); len(urls) > 0 {
		return urls[0].address
	}
	return ""
}
