# Logs actual CPU frequency (% of nominal 2.3 GHz) while in-cache work runs on 1..12 threads
$rows = @("threads,perf_pct,mhz,gups"); $base = (Get-CimInstance Win32_Processor).MaxClockSpeed
foreach ($t in 1,2,4,6,12) {
  $env:OMP_NUM_THREADS = $t
  $job = Start-Process -FilePath "bin\openmp.exe" -ArgumentList "--tier M --mode ensemble --tb 32 --members $([Math]::Max(12,[Math]::Min(32,12*$t))) --hours 48" -PassThru -NoNewWindow -RedirectStandardOutput "results\freq_tmp.txt"
  Start-Sleep -Milliseconds 1000
  $v = (Get-Counter '\Processor Information(_Total)\% Processor Performance' -SampleInterval 2 -MaxSamples 2).CounterSamples.CookedValue | Measure-Object -Average
  $job.WaitForExit(); $g = (Get-Content results\freq_tmp.txt | ConvertFrom-Json).gups
  $rows += "$t,$([Math]::Round($v.Average,1)),$([Math]::Round($v.Average*$base/100)),$g"
}
$rows | Set-Content results\freq.csv -Encoding ascii; Remove-Item results\freq_tmp.txt
