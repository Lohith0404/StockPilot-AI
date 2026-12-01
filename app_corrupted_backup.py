# Create a backup before changing anything
Copy-Item app.py app_before_update.py -Force

# Read the existing app
$content = Get-Content app.py -Raw

# Fix the accidental text in the withdrawal section, if present
$content = $content.Replace(
    "with withdraw_tab:   get me updated code",
    "with withdraw_tab:"
)

# Make text visible inside input fields
$css = @'
/* StockPilot readable input controls */
.stTextInput input,
.stTextArea textarea,
.stNumberInput input,
.stDateInput input {
    background-color: #ffffff !important;
    color: #111827 !important;
    -webkit-text-fill-color: #111827 !important;
    caret-color: #111827 !important;
}
.stTextInput input::placeholder,
.stTextArea textarea::placeholder {
    color: #6b7280 !important;
    -webkit-text-fill-color: #6b7280 !important;
    opacity: 1 !important;
}
div[data-baseweb="select"] > div {
    background-color: #ffffff !important;
}
div[data-baseweb="select"] input,
div[data-baseweb="select"] span {
    color: #111827 !important;
    -webkit-text-fill-color: #111827 !important;
}
'@

if (-not $content.Contains("StockPilot readable input controls")) {
    $content = $content.Replace("</style>", "$css`n</style>")
}

Set-Content app.py $content -Encoding UTF8

# Check Python syntax
python -m py_compile app.py