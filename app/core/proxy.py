"""Who is the real client? Forwarded headers are trusted ONLY when the direct peer is a configured proxy.

`X-Forwarded-For` is just a request header: any client can send `X-Forwarded-For: 1.2.3.4`. Believing it
unconditionally lets an attacker dodge IP rate limits and forge the address in audit logs. So:

  * the direct TCP peer is the only address we trust by default;
  * if (and only if) the peer is inside TRUSTED_PROXIES, we walk X-Forwarded-For from the RIGHT and take the
    first address that is not itself a trusted proxy. Entries further left are attacker-controlled.
"""
# this is proxy and client IP detection utility

# main purpose -> is to identify the tral client IP address safely, especially when our application runs behind Nginx, a load balance , reverse proxy

# we are using client IP address as key in rate limiter and audit logs
# we can't trust forwarded IP headers blindly, attacjkers can manipulate them

from __future__ import annotations

import ipaddress
from collections.abc import Iterable

# A network can be either IPv4 or IPv6.
Network = ipaddress.IPv4Network | ipaddress.IPv6Network

# Converts configured trusted proxy IP's into network objects
def parse_networks(spec: str) -> list[Network]:
    """Convert configured proxy IPs/CIDRs into network objects."""

    nets: list[Network] = []

    # Multiple proxy networks can be separated by commas.
    for part in spec.split(","):
        part = part.strip()

        if part:
            # Convert text such as 10.0.0.0/8 into an IP network.
            # strict=False also accepts individual IP addresses.
            nets.append(ipaddress.ip_network(part, strict=False))

    return nets


# Validates and parse an IP address
def _addr(text: str | None) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """Safely parse an IP address."""

    if not text:
        return None

    try:
        # Convert a string into an IPv4Address or IPv6Address.
        return ipaddress.ip_address(text.strip())

    except ValueError:
        # Invalid IP input returns None instead of crashing.
        return None


# Checks whether an IP belongs to a trusted proxy
def is_trusted(addr: str | None, networks: Iterable[Network]) -> bool:
    """Check whether an IP belongs to a trusted proxy network."""

    ip = _addr(addr)

    # Return True if the IP belongs to at least one trusted network.
    return ip is not None and any(ip in n for n in networks)


# Determines the actual cleint IP using the proxy chain
def client_ip(
    peer: str | None,
    forwarded_for: str | None,
    networks: list[Network]
) -> str | None:
    """Determine the client IP for rate limiting and audit logs."""

    # If there are no trusted proxies, or the direct peer is not trusted,
    # do not believe X-Forwarded-For.
    if (
        not networks
        or not is_trusted(peer, networks)
        or not forwarded_for
    ):
        return peer

    # X-Forwarded-For can contain multiple proxy addresses:
    # client, proxy1, proxy2
    hops = [
        h.strip()
        for h in forwarded_for.split(",")
        if h.strip()
    ]

    # Walk from the right because the nearest proxy is on the right.
    for hop in reversed(hops):

        # Parse each forwarded IP address.
        ip = _addr(hop)

        if ip is None:
            # Invalid chain: do not guess the client address.
            return peer

        # Find the first address that is NOT a trusted proxy.
        if not any(ip in n for n in networks):
            return str(ip)

    # If every address is a trusted proxy, fall back to the direct peer.
    return peer


# Creates a normalized IP-based rate-limit key
def limiter_key(ip: str | None) -> str:
    """Generate a normalized IP-based rate-limit key."""

    parsed = _addr(ip)

    # Invalid or missing IP: use the original value or unknown.
    if parsed is None:
        return ip or "unknown"

    # IPv6 users may have multiple addresses within the same /64.
    # Group them into one rate-limit bucket.
    if isinstance(parsed, ipaddress.IPv6Address):
        return str(ipaddress.ip_network(f"{parsed}/64", strict=False))

    # IPv4 uses the individual IP address as its bucket.
    return str(parsed)


# this file prevents users from manipulating their IP address through HTTP headers to bypass rate limits or falsify audit logs