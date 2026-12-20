const path = require("path");
const { getDefaultConfig } = require("expo/metro-config");

const projectRoot = __dirname;
const corePackageRoot = path.resolve(projectRoot, "../packages/offline-first-core-ts");
const sharedOfflineFirstRoot = path.resolve(projectRoot, "../shared/offline_first");

const config = getDefaultConfig(projectRoot);

config.watchFolders = [
  ...(config.watchFolders || []),
  corePackageRoot,
  sharedOfflineFirstRoot,
];

config.resolver = {
  ...config.resolver,
  nodeModulesPaths: [
    path.resolve(projectRoot, "node_modules"),
    path.resolve(projectRoot, "../node_modules"),
  ],
  extraNodeModules: {
    ...(config.resolver?.extraNodeModules || {}),
    "@hybrid-edge-ai/offline-first-core": corePackageRoot,
  },
};

module.exports = config;
