# Updates the GitHub repository About description and SEO topics via GitHub API.
# Token is read from git credential manager and never echoed.
$ErrorActionPreference = "Stop"
$repo = "sayomiyori/rtx3090-videogen-lab"

$description = @"
RTX 3090 (sm_86, 24 GiB) + EPYC 503 GiB RAM video & image generation lab: 4.56x MiniMax-H3 (51.3s vs 233.9s ComfyUI) and zero-penalty 5.43 GiB streaming on tela, 7.78x Wan 2.2 A14B FP8 (44.7s) via LightX2V 4-step LoRA, 2.51s ComfyUI+SageAttention & 2.83s edge-dit.cpp warm 1024px PNG, plus raw logs and borrow matrix.
"@
$description = ($description -replace "\s+", " ").Trim()

$topics = @(
  "rtx-3090", "rtx3090", "video-generation", "image-generation",
  "minimax-h3", "wan2-2", "flux2", "z-image-turbo",
  "tela", "comfyui", "edge-dit-cpp", "stable-diffusion-cpp",
  "lightx2v", "sageattention", "cache-dit", "mmgp",
  "cuda", "sm86", "vram-offloading", "inference-benchmark"
)

$cred = @("protocol=https", "host=github.com", "") | git credential fill
$token = ($cred | Where-Object { $_ -like "password=*" }).Substring(9)
if (-not $token) { throw "GitHub token not found in git credential manager" }

$headers = @{
  Authorization          = "token $token"
  Accept                 = "application/vnd.github+json"
  "X-GitHub-Api-Version" = "2022-11-28"
}

Write-Host "=== PATCH description ==="
$body = @{ description = $description } | ConvertTo-Json -Compress
Invoke-RestMethod -Method Patch -Uri "https://api.github.com/repos/$repo" `
  -Headers $headers -Body $body -ContentType "application/json" | Out-Null

Write-Host "=== PUT topics ==="
$tbody = @{ names = $topics } | ConvertTo-Json -Compress
Invoke-RestMethod -Method Put -Uri "https://api.github.com/repos/$repo/topics" `
  -Headers $headers -Body $tbody -ContentType "application/json" | Out-Null

Write-Host "=== verify ==="
$check = Invoke-RestMethod -Method Get -Uri "https://api.github.com/repos/$repo" -Headers $headers
"description ($($check.description.Length) chars): $($check.description)"
"topics ($($check.topics.Count)): $($check.topics -join ', ')"
