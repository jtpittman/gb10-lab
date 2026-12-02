#!/usr/bin/env bash
# Enforce zero container-initiated outbound WAN/LAN connections on a custom Docker bridge
# while permitting stateful replies to inbound HTTP requests.
set -euo pipefail

BR="${1:-br-llamacpp}"

if ! iptables -C DOCKER-USER -i "$BR" -m conntrack ! --ctstate ESTABLISHED,RELATED -j REJECT 2>/dev/null; then
  iptables -I DOCKER-USER 1 -i "$BR" -m conntrack ! --ctstate ESTABLISHED,RELATED -j REJECT
fi

if command -v ip6tables >/dev/null 2>&1; then
  if ip6tables -L DOCKER-USER >/dev/null 2>&1; then
    if ! ip6tables -C DOCKER-USER -i "$BR" -m conntrack ! --ctstate ESTABLISHED,RELATED -j REJECT 2>/dev/null; then
      ip6tables -I DOCKER-USER 1 -i "$BR" -m conntrack ! --ctstate ESTABLISHED,RELATED -j REJECT
    fi
  fi
fi

echo "Enforced zero-egress DOCKER-USER rules on $BR"
