/** @type {import('next').NextConfig} */

const repository = process.env.GITHUB_REPOSITORY ?? ''
const [owner, repo] = repository.split('/')
const isGitHubActions = process.env.GITHUB_ACTIONS === 'true'

// GitHub Pages project sites are served from /<repository>.
// User/organization sites (<owner>.github.io) are served from /.
const basePath =
  isGitHubActions && repo && repo !== `${owner}.github.io`
    ? `/${repo}`
    : ''

const nextConfig = {
  output: 'export',
  trailingSlash: true,
  basePath,
  env: {
    NEXT_PUBLIC_BASE_PATH: basePath,
  },
}

export default nextConfig
