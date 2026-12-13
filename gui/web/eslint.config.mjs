import coreWebVitals from "eslint-config-next/core-web-vitals";

const config = [
  ...coreWebVitals,
  { ignores: [".next/**", "out/**", "node_modules/**", "next-env.d.ts"] },
  {
    rules: {
      "react-hooks/exhaustive-deps": "warn",
      // New React Compiler rules in eslint-plugin-react-hooks 7 (via
      // eslint-config-next 16). Not checked before this upgrade: warn for now,
      // fix the 37 existing sites separately.
      "react-hooks/refs": "warn",
      "react-hooks/set-state-in-effect": "warn",
      "react-hooks/immutability": "warn",
    },
  },
];

export default config;
