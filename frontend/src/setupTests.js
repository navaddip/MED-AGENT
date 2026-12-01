import "@testing-library/jest-dom/vitest";

// Mock URL.createObjectURL / revokeObjectURL for jsdom preview tests
if (typeof URL.createObjectURL !== "function") {
  URL.createObjectURL = () => "blob:mock-xray-preview";
}
if (typeof URL.revokeObjectURL !== "function") {
  URL.revokeObjectURL = () => {};
}
