[CmdletBinding()]
param(
    [Parameter(Mandatory)] [string] $Cache,
    [ValidateSet('Mini', 'Small', 'Base')] [string[]] $Models = @('Mini', 'Small', 'Base')
)
$ErrorActionPreference = 'Stop'
$pins = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'pins.json') -Raw | ConvertFrom-Json
$names = @(
    foreach ($model in $Models) {
        switch ($model) {
            'Mini' { 'Kronos-mini'; 'Kronos-Tokenizer-2k' }
            'Small' { 'Kronos-small'; 'Kronos-Tokenizer-base' }
            'Base' { 'Kronos-base'; 'Kronos-Tokenizer-base' }
        }
    }
) | Select-Object -Unique

function Config-GitBlob([string] $Path) {
    $content = [IO.File]::ReadAllBytes($Path)
    $header = [Text.Encoding]::ASCII.GetBytes("blob $($content.Length)$([char]0)")
    $all = [byte[]]::new($header.Length + $content.Length)
    [Buffer]::BlockCopy($header, 0, $all, 0, $header.Length)
    [Buffer]::BlockCopy($content, 0, $all, $header.Length, $content.Length)
    $hash = [Security.Cryptography.SHA1]::Create()
    try { return ([BitConverter]::ToString($hash.ComputeHash($all))).Replace('-', '').ToLowerInvariant() }
    finally { $hash.Dispose() }
}
function Valid-File([string] $Path, [string] $Name, $Pin) {
    if (!(Test-Path -LiteralPath $Path -PathType Leaf)) { return $false }
    if ($Name -eq 'config.json') { return (Config-GitBlob $Path) -eq $Pin.config_git_blob }
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant() -eq $Pin.weights_sha256
}
New-Item -ItemType Directory -Path $Cache -Force | Out-Null
$root = (Resolve-Path -LiteralPath $Cache).Path
foreach ($name in $names) {
    $pin = $pins.artifacts.$name
    if (!$pin -or $pin.revision -notmatch '^[a-f0-9]{40}$') { throw "Invalid checkpoint pin: $name" }
    $directory = Join-Path $root $name
    New-Item -ItemType Directory -Path $directory -Force | Out-Null
    foreach ($filename in @('config.json', 'model.safetensors')) {
        $target = Join-Path $directory $filename
        if (Test-Path -LiteralPath $target) {
            if (!(Valid-File $target $filename $pin)) { throw "Existing checkpoint failed its pin: $name/$filename" }
            Write-Output "Verified existing $name/$filename"
            continue
        }
        $partial = Join-Path $directory ('.' + $filename + '.' + [Guid]::NewGuid().ToString('N') + '.partial')
        $uri = "https://huggingface.co/NeoQuasar/$name/resolve/$($pin.revision)/$filename"
        try {
            Write-Output "Downloading $name/$filename at pinned revision"
            Invoke-WebRequest -Uri $uri -OutFile $partial -UseBasicParsing
            if (!(Valid-File $partial $filename $pin)) { throw "Downloaded checkpoint failed its pin: $name/$filename" }
            [IO.File]::Move($partial, $target)
            Write-Output "Verified $name/$filename"
        } finally {
            if (Test-Path -LiteralPath $partial -PathType Leaf) { Remove-Item -LiteralPath $partial -Force }
        }
    }
}
