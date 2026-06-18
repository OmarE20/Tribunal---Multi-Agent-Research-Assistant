// Single source of truth for how each claim status looks in the UI.
export const STATUS = {
  supported: { label: "Supported", cls: "supported", icon: "✓", blurb: "A source states or entails this." },
  contradicted: { label: "Contradicted", cls: "contradicted", icon: "✗", blurb: "A source asserts the opposite." },
  unverifiable: { label: "Unverifiable", cls: "unverifiable", icon: "?", blurb: "Couldn't verify from the sources." },
  unchecked: { label: "Unchecked", cls: "unchecked", icon: "•", blurb: "Not yet verified." },
};

export function statusMeta(status) {
  return STATUS[status] || STATUS.unchecked;
}
