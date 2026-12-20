' launch_hidden.vbs <mode>
' Starts scripts\run_daily_tick.ps1 with window style 0 so no console window
' is ever shown, and waits for it so Task Scheduler still tracks the run.
Option Explicit

Dim shell, mode, root, runner, cmd
If WScript.Arguments.Count < 1 Then
    WScript.Echo "usage: wscript launch_hidden.vbs <tick|tick-1531|daily-lake|eod-promotion|evening-intel|cctv-evening|premarket-health-0810|bots-morning-0820|bots-intraday-1030|bots-intraday-1330|bots-postclose-1515|bots-postclose-1545|dashboard-server>"
    WScript.Quit 2
End If

mode = WScript.Arguments(0)
root = "D:\Orca\tapelock"
runner = root & "\scripts\run_daily_tick.ps1"

If Not CreateObject("Scripting.FileSystemObject").FileExists(runner) Then
    WScript.Quit 3
End If

cmd = "powershell.exe -NoProfile -NonInteractive -ExecutionPolicy Bypass -File """ & runner & """ -Mode " & mode

Set shell = CreateObject("WScript.Shell")
shell.CurrentDirectory = root
' Run(command, windowStyle=0 hidden, bWaitOnReturn=True)
WScript.Quit shell.Run(cmd, 0, True)
