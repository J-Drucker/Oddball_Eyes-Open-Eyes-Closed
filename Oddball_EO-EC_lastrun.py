#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
This experiment was created using PsychoPy3 Experiment Builder (v2026.1.3),
    on August 10, 2026, at 13:23
If you publish work using this script the most relevant publication is:

    Peirce J, Gray JR, Simpson S, MacAskill M, Höchenberger R, Sogo H, Kastman E, Lindeløv JK. (2019) 
        PsychoPy2: Experiments in behavior made easy Behav Res 51: 195. 
        https://doi.org/10.3758/s13428-018-01193-y

"""

# --- Import packages ---
from psychopy import locale_setup
from psychopy import prefs
from psychopy import plugins
plugins.activatePlugins()
from psychopy import sound, gui, visual, core, data, event, logging, clock, colors, layout, hardware
from psychopy.tools import environmenttools
from psychopy.constants import (
    NOT_STARTED, STARTED, PLAYING, PAUSED, STOPPED, STOPPING, FINISHED, PRESSED, 
    RELEASED, FOREVER, priority
)

import numpy as np  # whole numpy lib is available, prepend 'np.'
from numpy import (sin, cos, tan, log, log10, pi, average,
                   sqrt, std, deg2rad, rad2deg, linspace, asarray)
from numpy.random import random, randint, normal, shuffle, choice as randchoice
import os  # handy system and path functions
import sys  # to get file system encoding

import psychopy.iohub as io
from psychopy.hardware import keyboard

# Run 'Before Experiment' code from code
########################
# Set up Triggering
########################
# Assume no triggers
use_triggers = False        
# Define event codes
event_codes = {
    'frequent':8,
    'rare':9,
    'eyes_open_start':11,
    'eyes_open_stop':12,
    'eyes_closed_start':13,
    'eyes_closed_stop':14,
    'exp_start':62,
    'exp_stop':63,
}

########################
# Set up LSL
########################
try:
    from pylsl import StreamInfo, StreamOutlet
    # Configuration
    STREAM_NAME = "EventMarkers"
    STREAM_TYPE = "Markers"
    NUM_CHANNELS = 1  # Markers are single-channel
    SAMPLING_RATE = 0  # Irregular rate (events are asynchronous)
    CHANNEL_FORMAT = "int32"  # Markers are numbers

    outlet = StreamOutlet(StreamInfo(
        STREAM_NAME, STREAM_TYPE, NUM_CHANNELS, SAMPLING_RATE, CHANNEL_FORMAT, "EventMarkerStream"
        ))
    print('LSL marker stream activated!')
    use_triggers = True
    use_triggers_lsl = True
except Exception as e:
    print(e)
    print('LSL setup failed. Not sending LSL markers')
    use_triggers_lsl = False
    

########################
# Set up Cedrus
########################
import pyxid2

# get a list of all attached XID devices
devices = pyxid2.get_xid_devices()

# If no attached c-pod, don't try to send triggers
try:
    dev = devices[0] # get the first device to use
    dev.reset_timer()
    dev.set_pulse_duration(10)
    use_triggers = True
    use_triggers_cpod = True
    print(f"Cedrus TTL activated! Device: {dev}")
except IndexError as e:
    print(e)
    print("No Cedrus device found. Script will run without TTL triggers.")
    use_triggers_cpod = False
# This could still fail for some other reason
except Exception as e:
    print(e)
    print("Failure to connect to Cedrus. Script will run without triggers.")
    use_triggers_cpod = False
# --- Setup global variables (available in all functions) ---
# create a device manager to handle hardware (keyboards, mice, mirophones, speakers, etc.)
deviceManager = hardware.DeviceManager()
# ensure that relative paths start from the same directory as this script
_thisDir = os.path.dirname(os.path.abspath(__file__))
# store info about the experiment session
psychopyVersion = '2026.1.3'
expName = 'Oddball_EO-EC'  # from the Builder filename that created this script
expVersion = ''
# a list of functions to run when the experiment ends (starts off blank)
runAtExit = []
# information about this experiment
expInfo = {
    'auto_advance': False,
    'participant': 'p000',
    'session': 's000',
    'date|hid': data.getDateStr(),
    'expName|hid': expName,
    'expVersion|hid': expVersion,
    'psychopyVersion|hid': psychopyVersion,
}

# --- Define some variables which will change depending on pilot mode ---
'''
To run in pilot mode, either use the run/pilot toggle in Builder, Coder and Runner, 
or run the experiment with `--pilot` as an argument. To change what pilot 
#mode does, check out the 'Pilot mode' tab in preferences.
'''
# work out from system args whether we are running in pilot mode
PILOTING = core.setPilotModeFromArgs()
# start off with values from experiment settings
_fullScr = True
_winSize = [1440, 900]
# if in pilot mode, apply overrides according to preferences
if PILOTING:
    # force windowed mode
    if prefs.piloting['forceWindowed']:
        _fullScr = False
        # set window size
        _winSize = prefs.piloting['forcedWindowSize']
    # replace default participant ID
    if prefs.piloting['replaceParticipantID']:
        expInfo['participant'] = 'pilot'

def showExpInfoDlg(expInfo):
    """
    Show participant info dialog.
    Parameters
    ==========
    expInfo : dict
        Information about this experiment.
    
    Returns
    ==========
    dict
        Information about this experiment.
    """
    # show participant info dialog
    dlg = gui.DlgFromDict(
        dictionary=expInfo, sortKeys=False, title=expName, alwaysOnTop=True
    )
    if dlg.OK == False:
        core.quit()  # user pressed cancel
    # return expInfo
    return expInfo


def setupData(expInfo, dataDir=None):
    """
    Make an ExperimentHandler to handle trials and saving.
    
    Parameters
    ==========
    expInfo : dict
        Information about this experiment, created by the `setupExpInfo` function.
    dataDir : Path, str or None
        Folder to save the data to, leave as None to create a folder in the current directory.    
    Returns
    ==========
    psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    """
    # remove dialog-specific syntax from expInfo
    for key, val in expInfo.copy().items():
        newKey, _ = data.utils.parsePipeSyntax(key)
        expInfo[newKey] = expInfo.pop(key)
    
    # data file name stem = absolute path + name; later add .psyexp, .csv, .log, etc
    if dataDir is None:
        dataDir = _thisDir
    filename = u'data/%s_%s_%s' % (expInfo['participant'], expName, expInfo['date'])
    # make sure filename is relative to dataDir
    if os.path.isabs(filename):
        dataDir = os.path.commonprefix([dataDir, filename])
        filename = os.path.relpath(filename, dataDir)
    
    # an ExperimentHandler isn't essential but helps with data saving
    thisExp = data.ExperimentHandler(
        name=expName, version=expVersion,
        extraInfo=expInfo, runtimeInfo=None,
        originPath='C:\\dev\\Oddball_EO-EC\\Oddball_EO-EC_lastrun.py',
        savePickle=True, saveWideText=True,
        dataFileName=dataDir + os.sep + filename, sortColumns='time'
    )
    # store pilot mode in data file
    thisExp.addData('piloting', PILOTING, priority=priority.LOW)
    thisExp.setPriority('thisRow.t', priority.CRITICAL)
    thisExp.setPriority('expName', priority.LOW)
    # return experiment handler
    return thisExp


def setupLogging(filename):
    """
    Setup a log file and tell it what level to log at.
    
    Parameters
    ==========
    filename : str or pathlib.Path
        Filename to save log file and data files as, doesn't need an extension.
    
    Returns
    ==========
    psychopy.logging.LogFile
        Text stream to receive inputs from the logging system.
    """
    # set how much information should be printed to the console / app
    if PILOTING:
        logging.console.setLevel(
            prefs.piloting['pilotConsoleLoggingLevel']
        )
    else:
        logging.console.setLevel('warning')
    # save a log file for detail verbose info
    logFile = logging.LogFile(filename+'.log')
    if PILOTING:
        logFile.setLevel(
            prefs.piloting['pilotLoggingLevel']
        )
    else:
        logFile.setLevel(
            logging.getLevel('warning')
        )
    
    return logFile


def setupWindow(expInfo=None, win=None):
    """
    Setup the Window
    
    Parameters
    ==========
    expInfo : dict
        Information about this experiment, created by the `setupExpInfo` function.
    win : psychopy.visual.Window
        Window to setup - leave as None to create a new window.
    
    Returns
    ==========
    psychopy.visual.Window
        Window in which to run this experiment.
    """
    if PILOTING:
        logging.debug('Fullscreen settings ignored as running in pilot mode.')
    
    if win is None:
        # if not given a window to setup, make one
        win = visual.Window(
            size=_winSize, fullscr=_fullScr, screen=0,
            winType='pyglet', allowGUI=False, allowStencil=False,
            monitor='testMonitor', color=[0,0,0], colorSpace='rgb',
            backgroundImage='', backgroundFit='none',
            blendMode='avg', useFBO=True,
            units='height',
            checkTiming=False  # we're going to do this ourselves in a moment
        )
    else:
        # if we have a window, just set the attributes which are safe to set
        win.color = [0,0,0]
        win.colorSpace = 'rgb'
        win.backgroundImage = ''
        win.backgroundFit = 'none'
        win.units = 'height'
    win.hideMessage()
    if PILOTING:
        # show a visual indicator if we're in piloting mode
        if prefs.piloting['showPilotingIndicator']:
            win.showPilotingIndicator()
        # always show the mouse in piloting mode
        if prefs.piloting['forceMouseVisible']:
            win.mouseVisible = True
    
    return win


def setupDevices(expInfo, thisExp, win):
    """
    Setup whatever devices are available (mouse, keyboard, speaker, eyetracker, etc.) and add them to 
    the device manager (deviceManager)
    
    Parameters
    ==========
    expInfo : dict
        Information about this experiment, created by the `setupExpInfo` function.
    thisExp : psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    win : psychopy.visual.Window
        Window in which to run this experiment.
    Returns
    ==========
    bool
        True if completed successfully.
    """
    # --- Setup input devices ---
    ioConfig = {}
    
    # Setup iohub keyboard
    ioConfig['Keyboard'] = dict(use_keymap='psychopy')
    
    # Setup iohub experiment
    ioConfig['Experiment'] = dict(filename=thisExp.dataFileName)
    
    # Start ioHub server
    ioServer = io.launchHubServer(window=win, **ioConfig)
    
    # store ioServer object in the device manager
    deviceManager.ioServer = ioServer
    
    # create a default keyboard (e.g. to check for escape)
    if deviceManager.getDevice('defaultKeyboard') is None:
        deviceManager.addDevice(
            deviceClass='keyboard', deviceName='defaultKeyboard', backend='iohub'
        )
    # return True if completed successfully
    return True

def pauseExperiment(thisExp, win=None, timers=[], currentRoutine=None):
    """
    Pause this experiment, preventing the flow from advancing to the next routine until resumed.
    
    Parameters
    ==========
    thisExp : psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    win : psychopy.visual.Window
        Window for this experiment.
    timers : list, tuple
        List of timers to reset once pausing is finished.
    currentRoutine : psychopy.data.Routine
        Current Routine we are in at time of pausing, if any. This object tells PsychoPy what Components to pause/play/dispatch.
    """
    # if we are not paused, do nothing
    if thisExp.status != PAUSED:
        return
    
    # start a timer to figure out how long we're paused for
    pauseTimer = core.Clock()
    # pause any playback components
    if currentRoutine is not None:
        for comp in currentRoutine.getPlaybackComponents():
            comp.pause()
    # make sure we have a keyboard
    defaultKeyboard = deviceManager.getDevice('defaultKeyboard')
    if defaultKeyboard is None:
        defaultKeyboard = deviceManager.addKeyboard(
            deviceClass='keyboard',
            deviceName='defaultKeyboard',
            backend='ioHub',
        )
    # run a while loop while we wait to unpause
    while thisExp.status == PAUSED:
        # check for quit (typically the Esc key)
        if defaultKeyboard.getKeys(keyList=['escape']):
            endExperiment(thisExp, win=win)
        # dispatch messages on response components
        if currentRoutine is not None:
            for comp in currentRoutine.getDispatchComponents():
                comp.device.dispatchMessages()
        # sleep 1ms so other threads can execute
        clock.time.sleep(0.001)
    # if stop was requested while paused, quit
    if thisExp.status == FINISHED:
        endExperiment(thisExp, win=win)
    # resume any playback components
    if currentRoutine is not None:
        for comp in currentRoutine.getPlaybackComponents():
            comp.play()
    # reset any timers
    for timer in timers:
        timer.addTime(-pauseTimer.getTime())


def run(expInfo, thisExp, win, globalClock=None, thisSession=None):
    """
    Run the experiment flow.
    
    Parameters
    ==========
    expInfo : dict
        Information about this experiment, created by the `setupExpInfo` function.
    thisExp : psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    psychopy.visual.Window
        Window in which to run this experiment.
    globalClock : psychopy.core.clock.Clock or None
        Clock to get global time from - supply None to make a new one.
    thisSession : psychopy.session.Session or None
        Handle of the Session object this experiment is being run from, if any.
    """
    # mark experiment as started
    thisExp.status = STARTED
    # update experiment info
    expInfo['date'] = data.getDateStr()
    expInfo['expName'] = expName
    expInfo['expVersion'] = expVersion
    expInfo['psychopyVersion'] = psychopyVersion
    # make sure window is set to foreground to prevent losing focus
    win.winHandle.activate()
    # make sure variables created by exec are available globally
    exec = environmenttools.setExecEnvironment(globals())
    # get device handles from dict of input devices
    ioServer = deviceManager.ioServer
    # get/create a default keyboard (e.g. to check for escape)
    defaultKeyboard = deviceManager.getDevice('defaultKeyboard')
    if defaultKeyboard is None:
        deviceManager.addDevice(
            deviceClass='keyboard', deviceName='defaultKeyboard', backend='ioHub'
        )
    eyetracker = deviceManager.getDevice('eyetracker')
    # make sure we're running in the directory for this experiment
    os.chdir(_thisDir)
    # get filename from ExperimentHandler for convenience
    filename = thisExp.dataFileName
    frameTolerance = 0.001  # how close to onset before 'same' frame
    endExpNow = False  # flag for 'escape' or other condition => quit the exp
    # get frame duration from frame rate in expInfo
    if 'frameRate' in expInfo and expInfo['frameRate'] is not None:
        frameDur = 1.0 / round(expInfo['frameRate'])
    else:
        frameDur = 1.0 / 60.0  # could not measure, so guess
    
    # Start Code - component code to be run after the window creation
    
    # --- Initialize components for Routine "Oddball_Instruction" ---
    Instruction_Oddball = visual.TextStim(win=win, name='Instruction_Oddball',
        text='You will see a sequence of Os and Xs. Silently count the Xs in your head.\n\n<Press the spacebar to continue>',
        font='Arial',
        units='norm', pos=(0, 0), draggable=False, height=0.1, wrapWidth=1.8, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    key_instruct_2 = keyboard.Keyboard(deviceName='defaultKeyboard')
    
    # --- Initialize components for Routine "Countdown" ---
    text_countdown = visual.TextStim(win=win, name='text_countdown',
        text='',
        font='Open Sans',
        pos=(0, 0), draggable=False, height=0.1, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    
    # --- Initialize components for Routine "Oddball_Trial" ---
    Fixation = visual.TextStim(win=win, name='Fixation',
        text='+',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    Stimulus = visual.TextStim(win=win, name='Stimulus',
        text=None,
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-1.0);
    # Run 'Begin Experiment' code from code
    # Are we testing the code out, such that we don't want to require human interaction?
    #auto_advance = False
    auto_advance = expInfo['auto_advance']
    
    # Stimuli
    import pandas as pd
    import numpy as np
    
    # Parameters
    n_trials = 10 # trials in a block
    # There are 4 blocks per run, hardcoded
    n_runs = 4 # runs per experiment
    fixation_duration = 1.5
    stimulus_duration = .5
    
    # Create the stimulus set as a 3D array (runs, block, trials)
    stimulus_values = np.empty((n_runs, 4, n_trials), dtype=str)
    for run in range(n_runs):
        for block, n_rare in enumerate(np.random.permutation([1,2,2,3])):
            stimulus_values[run, block, :] = np.random.permutation(np.repeat(['X','O'], [n_rare,n_trials-n_rare]))
    
    # Marker to start the experiment
    if use_triggers:
        if use_triggers_cpod:
            dev.activate_line(bitmask=event_codes['exp_start']) # start of the experiment
        if use_triggers_lsl:
            outlet.push_sample([event_codes['exp_start']]) # start of the experiment
    
    
    # --- Initialize components for Routine "Oddball_Response" ---
    Response_Prompt_Oddball = visual.TextStim(win=win, name='Response_Prompt_Oddball',
        text='How many Xs did you count? Press the appropriate number key.',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    key_oddball_response = keyboard.Keyboard(deviceName='defaultKeyboard')
    
    # --- Initialize components for Routine "Feedback" ---
    fb = visual.TextStim(win=win, name='fb',
        text='',
        font='Open Sans',
        pos=(0, 0), draggable=False, height=0.1, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=-1.0);
    # Set experiment start values for variable component fb_text
    fb_text = ''
    fb_textContainer = []
    
    # --- Initialize components for Routine "Eyes_Closed_Instruction" ---
    Instruction_EC = visual.TextStim(win=win, name='Instruction_EC',
        text='Please close your eyes and relax. When you hear the BEEP, open your eyes again.\n\n<Press the spacebar to continue>',
        font='Arial',
        units='norm', pos=(0, 0), draggable=False, height=0.1, wrapWidth=1.8, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    key_instruct = keyboard.Keyboard(deviceName='defaultKeyboard')
    
    # --- Initialize components for Routine "Eyes_Closed_Condition" ---
    Close_Your_Eyes = visual.TextStim(win=win, name='Close_Your_Eyes',
        text='Close your eyes until you hear the BEEP',
        font='Arial',
        pos=(0, 0), draggable=False, height=0.05, wrapWidth=None, ori=0.0, 
        color='white', colorSpace='rgb', opacity=None, 
        languageStyle='LTR',
        depth=0.0);
    # set audio backend
    sound.Sound.backend = 'ptb'
    Beep = sound.Sound(
        'A', 
        secs=.3, 
        stereo=True, 
        hamming=True, 
        speaker=None,    name='Beep'
    )
    Beep.setVolume(1.0)
    
    # create some handy timers
    
    # global clock to track the time since experiment started
    if globalClock is None:
        # create a clock if not given one
        globalClock = core.Clock()
    if isinstance(globalClock, str):
        # if given a string, make a clock accoridng to it
        if globalClock == 'float':
            # get timestamps as a simple value
            globalClock = core.Clock(format='float')
        elif globalClock == 'iso':
            # get timestamps in ISO format
            globalClock = core.Clock(format='%Y-%m-%d_%H:%M:%S.%f%z')
        else:
            # get timestamps in a custom format
            globalClock = core.Clock(format=globalClock)
    if ioServer is not None:
        ioServer.syncClock(globalClock)
    logging.setDefaultClock(globalClock)
    if eyetracker is not None:
        eyetracker.enableEventReporting()
    # routine timer to track time remaining of each (possibly non-slip) routine
    routineTimer = core.Clock()
    win.flip()  # flip window to reset last flip timer
    # store the exact time the global clock started
    expInfo['expStart'] = data.getDateStr(
        format='%Y-%m-%d %Hh%M.%S.%f %z', fractionalSecondDigits=6
    )
    
    # set up handler to look after randomisation of conditions etc
    runs = data.TrialHandler2(
        name='runs',
        nReps=n_runs, 
        method='random', 
        extraInfo=expInfo, 
        originPath=-1, 
        trialList=[None], 
        seed=None, 
        isTrials=True, 
    )
    thisExp.addLoop(runs)  # add the loop to the experiment
    thisRun = runs.trialList[0]  # so we can initialise stimuli with some values
    # abbreviate parameter names if possible (e.g. rgb = thisRun.rgb)
    if thisRun != None:
        for paramName in thisRun:
            globals()[paramName] = thisRun[paramName]
    if thisSession is not None:
        # if running in a Session with a Liaison client, send data up to now
        thisSession.sendExperimentData()
    
    for thisRun in runs:
        runs.status = STARTED
        if hasattr(thisRun, 'status'):
            thisRun.status = STARTED
        currentLoop = runs
        thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
        if thisSession is not None:
            # if running in a Session with a Liaison client, send data up to now
            thisSession.sendExperimentData()
        # abbreviate parameter names if possible (e.g. rgb = thisRun.rgb)
        if thisRun != None:
            for paramName in thisRun:
                globals()[paramName] = thisRun[paramName]
        
        # set up handler to look after randomisation of conditions etc
        oddball_blocks = data.TrialHandler2(
            name='oddball_blocks',
            nReps=4.0, 
            method='sequential', 
            extraInfo=expInfo, 
            originPath=-1, 
            trialList=[None], 
            seed=None, 
            isTrials=True, 
        )
        thisExp.addLoop(oddball_blocks)  # add the loop to the experiment
        thisOddball_block = oddball_blocks.trialList[0]  # so we can initialise stimuli with some values
        # abbreviate parameter names if possible (e.g. rgb = thisOddball_block.rgb)
        if thisOddball_block != None:
            for paramName in thisOddball_block:
                globals()[paramName] = thisOddball_block[paramName]
        if thisSession is not None:
            # if running in a Session with a Liaison client, send data up to now
            thisSession.sendExperimentData()
        
        for thisOddball_block in oddball_blocks:
            oddball_blocks.status = STARTED
            if hasattr(thisOddball_block, 'status'):
                thisOddball_block.status = STARTED
            currentLoop = oddball_blocks
            thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
            if thisSession is not None:
                # if running in a Session with a Liaison client, send data up to now
                thisSession.sendExperimentData()
            # abbreviate parameter names if possible (e.g. rgb = thisOddball_block.rgb)
            if thisOddball_block != None:
                for paramName in thisOddball_block:
                    globals()[paramName] = thisOddball_block[paramName]
            
            # --- Prepare to start Routine "Oddball_Instruction" ---
            # create an object to store info about Routine Oddball_Instruction
            Oddball_Instruction = data.Routine(
                name='Oddball_Instruction',
                components=[Instruction_Oddball, key_instruct_2],
            )
            Oddball_Instruction.status = NOT_STARTED
            continueRoutine = True
            # update component parameters for each repeat
            # create starting attributes for key_instruct_2
            key_instruct_2.keys = []
            key_instruct_2.rt = []
            _key_instruct_2_allKeys = []
            # store start times for Oddball_Instruction
            Oddball_Instruction.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
            Oddball_Instruction.tStart = globalClock.getTime(format='float')
            Oddball_Instruction.status = STARTED
            thisExp.addData('Oddball_Instruction.started', Oddball_Instruction.tStart)
            Oddball_Instruction.maxDuration = None
            # skip Routine Oddball_Instruction if its 'Skip if' condition is True
            Oddball_Instruction.skipped = continueRoutine and not (auto_advance)
            continueRoutine = Oddball_Instruction.skipped
            # keep track of which components have finished
            Oddball_InstructionComponents = Oddball_Instruction.components
            for thisComponent in Oddball_Instruction.components:
                thisComponent.tStart = None
                thisComponent.tStop = None
                thisComponent.tStartRefresh = None
                thisComponent.tStopRefresh = None
                if hasattr(thisComponent, 'status'):
                    thisComponent.status = NOT_STARTED
            # reset timers
            t = 0
            _timeToFirstFrame = win.getFutureFlipTime(clock="now")
            frameN = -1
            
            # --- Run Routine "Oddball_Instruction" ---
            thisExp.currentRoutine = Oddball_Instruction
            Oddball_Instruction.forceEnded = routineForceEnded = not continueRoutine
            while continueRoutine:
                # if trial has changed, end Routine now
                if hasattr(thisOddball_block, 'status') and thisOddball_block.status == STOPPING:
                    continueRoutine = False
                # get current time
                t = routineTimer.getTime()
                tThisFlip = win.getFutureFlipTime(clock=routineTimer)
                tThisFlipGlobal = win.getFutureFlipTime(clock=None)
                frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
                # update/draw components on each frame
                
                # *Instruction_Oddball* updates
                
                # if Instruction_Oddball is starting this frame...
                if Instruction_Oddball.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                    # keep track of start time/frame for later
                    Instruction_Oddball.frameNStart = frameN  # exact frame index
                    Instruction_Oddball.tStart = t  # local t and not account for scr refresh
                    Instruction_Oddball.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(Instruction_Oddball, 'tStartRefresh')  # time at next scr refresh
                    # update status
                    Instruction_Oddball.status = STARTED
                    Instruction_Oddball.setAutoDraw(True)
                
                # if Instruction_Oddball is active this frame...
                if Instruction_Oddball.status == STARTED:
                    # update params
                    pass
                
                # if Instruction_Oddball is stopping this frame...
                if Instruction_Oddball.status == STARTED:
                    if bool(auto_advance):
                        # keep track of stop time/frame for later
                        Instruction_Oddball.tStop = t  # not accounting for scr refresh
                        Instruction_Oddball.tStopRefresh = tThisFlipGlobal  # on global time
                        Instruction_Oddball.frameNStop = frameN  # exact frame index
                        # update status
                        Instruction_Oddball.status = FINISHED
                        Instruction_Oddball.setAutoDraw(False)
                
                # *key_instruct_2* updates
                waitOnFlip = False
                
                # if key_instruct_2 is starting this frame...
                if key_instruct_2.status == NOT_STARTED and tThisFlip >= 0-frameTolerance:
                    # keep track of start time/frame for later
                    key_instruct_2.frameNStart = frameN  # exact frame index
                    key_instruct_2.tStart = t  # local t and not account for scr refresh
                    key_instruct_2.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(key_instruct_2, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'key_instruct_2.started')
                    # update status
                    key_instruct_2.status = STARTED
                    # keyboard checking is just starting
                    waitOnFlip = True
                    win.callOnFlip(key_instruct_2.clock.reset)  # t=0 on next screen flip
                    win.callOnFlip(key_instruct_2.clearEvents, eventType='keyboard')  # clear events on next screen flip
                if key_instruct_2.status == STARTED and not waitOnFlip:
                    theseKeys = key_instruct_2.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
                    _key_instruct_2_allKeys.extend(theseKeys)
                    if len(_key_instruct_2_allKeys):
                        key_instruct_2.keys = _key_instruct_2_allKeys[0].name  # just the first key pressed
                        key_instruct_2.rt = _key_instruct_2_allKeys[0].rt
                        key_instruct_2.duration = _key_instruct_2_allKeys[0].duration
                        # a response ends the routine
                        continueRoutine = False
                
                # check for quit (typically the Esc key)
                if defaultKeyboard.getKeys(keyList=["escape"]):
                    thisExp.status = FINISHED
                if thisExp.status == FINISHED or endExpNow:
                    endExperiment(thisExp, win=win)
                    return
                # pause experiment here if requested
                if thisExp.status == PAUSED:
                    pauseExperiment(
                        thisExp=thisExp, 
                        win=win, 
                        timers=[routineTimer, globalClock], 
                        currentRoutine=Oddball_Instruction,
                    )
                    # skip the frame we paused on
                    continue
                
                # has a Component requested the Routine to end?
                if not continueRoutine:
                    Oddball_Instruction.forceEnded = routineForceEnded = True
                # has the Routine been forcibly ended?
                if Oddball_Instruction.forceEnded or routineForceEnded:
                    break
                # has every Component finished?
                continueRoutine = False
                for thisComponent in Oddball_Instruction.components:
                    if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                        continueRoutine = True
                        break  # at least one component has not yet finished
                
                # refresh the screen
                if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                    win.flip()
            
            # --- Ending Routine "Oddball_Instruction" ---
            for thisComponent in Oddball_Instruction.components:
                if hasattr(thisComponent, "setAutoDraw"):
                    thisComponent.setAutoDraw(False)
            # store stop times for Oddball_Instruction
            Oddball_Instruction.tStop = globalClock.getTime(format='float')
            Oddball_Instruction.tStopRefresh = tThisFlipGlobal
            thisExp.addData('Oddball_Instruction.stopped', Oddball_Instruction.tStop)
            # check responses
            if key_instruct_2.keys in ['', [], None]:  # No response was made
                key_instruct_2.keys = None
            oddball_blocks.addData('key_instruct_2.keys',key_instruct_2.keys)
            if key_instruct_2.keys != None:  # we had a response
                oddball_blocks.addData('key_instruct_2.rt', key_instruct_2.rt)
                oddball_blocks.addData('key_instruct_2.duration', key_instruct_2.duration)
            # the Routine "Oddball_Instruction" was not non-slip safe, so reset the non-slip timer
            routineTimer.reset()
            
            # --- Prepare to start Routine "Countdown" ---
            # create an object to store info about Routine Countdown
            Countdown = data.Routine(
                name='Countdown',
                components=[text_countdown],
            )
            Countdown.status = NOT_STARTED
            continueRoutine = True
            # update component parameters for each repeat
            # store start times for Countdown
            Countdown.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
            Countdown.tStart = globalClock.getTime(format='float')
            Countdown.status = STARTED
            thisExp.addData('Countdown.started', Countdown.tStart)
            Countdown.maxDuration = None
            # skip Routine Countdown if its 'Skip if' condition is True
            Countdown.skipped = continueRoutine and not (auto_advance)
            continueRoutine = Countdown.skipped
            # keep track of which components have finished
            CountdownComponents = Countdown.components
            for thisComponent in Countdown.components:
                thisComponent.tStart = None
                thisComponent.tStop = None
                thisComponent.tStartRefresh = None
                thisComponent.tStopRefresh = None
                if hasattr(thisComponent, 'status'):
                    thisComponent.status = NOT_STARTED
            # reset timers
            t = 0
            _timeToFirstFrame = win.getFutureFlipTime(clock="now")
            frameN = -1
            
            # --- Run Routine "Countdown" ---
            thisExp.currentRoutine = Countdown
            Countdown.forceEnded = routineForceEnded = not continueRoutine
            while continueRoutine and routineTimer.getTime() < 3.0:
                # if trial has changed, end Routine now
                if hasattr(thisOddball_block, 'status') and thisOddball_block.status == STOPPING:
                    continueRoutine = False
                # get current time
                t = routineTimer.getTime()
                tThisFlip = win.getFutureFlipTime(clock=routineTimer)
                tThisFlipGlobal = win.getFutureFlipTime(clock=None)
                frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
                # update/draw components on each frame
                
                # *text_countdown* updates
                
                # if text_countdown is starting this frame...
                if text_countdown.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                    # keep track of start time/frame for later
                    text_countdown.frameNStart = frameN  # exact frame index
                    text_countdown.tStart = t  # local t and not account for scr refresh
                    text_countdown.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(text_countdown, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'text_countdown.started')
                    # update status
                    text_countdown.status = STARTED
                    text_countdown.setAutoDraw(True)
                
                # if text_countdown is active this frame...
                if text_countdown.status == STARTED:
                    # update params
                    text_countdown.setText(str(3-int(t)), log=False)
                
                # if text_countdown is stopping this frame...
                if text_countdown.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > text_countdown.tStartRefresh + 3-frameTolerance:
                        # keep track of stop time/frame for later
                        text_countdown.tStop = t  # not accounting for scr refresh
                        text_countdown.tStopRefresh = tThisFlipGlobal  # on global time
                        text_countdown.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'text_countdown.stopped')
                        # update status
                        text_countdown.status = FINISHED
                        text_countdown.setAutoDraw(False)
                
                # check for quit (typically the Esc key)
                if defaultKeyboard.getKeys(keyList=["escape"]):
                    thisExp.status = FINISHED
                if thisExp.status == FINISHED or endExpNow:
                    endExperiment(thisExp, win=win)
                    return
                # pause experiment here if requested
                if thisExp.status == PAUSED:
                    pauseExperiment(
                        thisExp=thisExp, 
                        win=win, 
                        timers=[routineTimer, globalClock], 
                        currentRoutine=Countdown,
                    )
                    # skip the frame we paused on
                    continue
                
                # has a Component requested the Routine to end?
                if not continueRoutine:
                    Countdown.forceEnded = routineForceEnded = True
                # has the Routine been forcibly ended?
                if Countdown.forceEnded or routineForceEnded:
                    break
                # has every Component finished?
                continueRoutine = False
                for thisComponent in Countdown.components:
                    if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                        continueRoutine = True
                        break  # at least one component has not yet finished
                
                # refresh the screen
                if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                    win.flip()
            
            # --- Ending Routine "Countdown" ---
            for thisComponent in Countdown.components:
                if hasattr(thisComponent, "setAutoDraw"):
                    thisComponent.setAutoDraw(False)
            # store stop times for Countdown
            Countdown.tStop = globalClock.getTime(format='float')
            Countdown.tStopRefresh = tThisFlipGlobal
            thisExp.addData('Countdown.stopped', Countdown.tStop)
            # Run 'End Routine' code from EO_begin_marker
            # Send a marker to start the Eyes Open condition
            if use_triggers:
                if use_triggers_cpod:
                    dev.activate_line(bitmask=event_codes['eyes_open_start'])
                if use_triggers_lsl:
                    outlet.push_sample([event_codes['eyes_open_start']])
            # using non-slip timing so subtract the expected duration of this Routine (unless ended on request)
            if Countdown.maxDurationReached:
                routineTimer.addTime(-Countdown.maxDuration)
            elif Countdown.forceEnded:
                routineTimer.reset()
            else:
                routineTimer.addTime(-3.000000)
            
            # set up handler to look after randomisation of conditions etc
            oddball_trials = data.TrialHandler2(
                name='oddball_trials',
                nReps=n_trials, 
                method='sequential', 
                extraInfo=expInfo, 
                originPath=-1, 
                trialList=[None], 
                seed=None, 
                isTrials=True, 
            )
            thisExp.addLoop(oddball_trials)  # add the loop to the experiment
            thisOddball_trial = oddball_trials.trialList[0]  # so we can initialise stimuli with some values
            # abbreviate parameter names if possible (e.g. rgb = thisOddball_trial.rgb)
            if thisOddball_trial != None:
                for paramName in thisOddball_trial:
                    globals()[paramName] = thisOddball_trial[paramName]
            if thisSession is not None:
                # if running in a Session with a Liaison client, send data up to now
                thisSession.sendExperimentData()
            
            for thisOddball_trial in oddball_trials:
                oddball_trials.status = STARTED
                if hasattr(thisOddball_trial, 'status'):
                    thisOddball_trial.status = STARTED
                currentLoop = oddball_trials
                thisExp.timestampOnFlip(win, 'thisRow.t', format=globalClock.format)
                if thisSession is not None:
                    # if running in a Session with a Liaison client, send data up to now
                    thisSession.sendExperimentData()
                # abbreviate parameter names if possible (e.g. rgb = thisOddball_trial.rgb)
                if thisOddball_trial != None:
                    for paramName in thisOddball_trial:
                        globals()[paramName] = thisOddball_trial[paramName]
                
                # --- Prepare to start Routine "Oddball_Trial" ---
                # create an object to store info about Routine Oddball_Trial
                Oddball_Trial = data.Routine(
                    name='Oddball_Trial',
                    components=[Fixation, Stimulus],
                )
                Oddball_Trial.status = NOT_STARTED
                continueRoutine = True
                # update component parameters for each repeat
                # Run 'Begin Routine' code from code
                # Set the stimulus value from the array created at the beginning of the experiment
                stimulus_value = stimulus_values[
                    runs.thisN, # run 0-3
                    oddball_blocks.thisN, # block 0-3
                    oddball_trials.thisN # trial 0-9
                ]
                
                Stimulus.text = stimulus_value
                
                # Set a flag indicating that the stimulus has not yet been presented
                stim_presented = False
                
                # Set the event code to send with the stimulus. 8 for frequent, 9 for rare
                if use_triggers:
                    if stimulus_value=='O':
                        event_code = event_codes['frequent']
                    elif stimulus_value=='X':
                        event_code = event_codes['rare']
                    else:
                        raise
                # store start times for Oddball_Trial
                Oddball_Trial.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
                Oddball_Trial.tStart = globalClock.getTime(format='float')
                Oddball_Trial.status = STARTED
                thisExp.addData('Oddball_Trial.started', Oddball_Trial.tStart)
                Oddball_Trial.maxDuration = None
                # keep track of which components have finished
                Oddball_TrialComponents = Oddball_Trial.components
                for thisComponent in Oddball_Trial.components:
                    thisComponent.tStart = None
                    thisComponent.tStop = None
                    thisComponent.tStartRefresh = None
                    thisComponent.tStopRefresh = None
                    if hasattr(thisComponent, 'status'):
                        thisComponent.status = NOT_STARTED
                # reset timers
                t = 0
                _timeToFirstFrame = win.getFutureFlipTime(clock="now")
                frameN = -1
                
                # --- Run Routine "Oddball_Trial" ---
                thisExp.currentRoutine = Oddball_Trial
                Oddball_Trial.forceEnded = routineForceEnded = not continueRoutine
                while continueRoutine:
                    # if trial has changed, end Routine now
                    if hasattr(thisOddball_trial, 'status') and thisOddball_trial.status == STOPPING:
                        continueRoutine = False
                    # get current time
                    t = routineTimer.getTime()
                    tThisFlip = win.getFutureFlipTime(clock=routineTimer)
                    tThisFlipGlobal = win.getFutureFlipTime(clock=None)
                    frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
                    # update/draw components on each frame
                    
                    # *Fixation* updates
                    
                    # if Fixation is starting this frame...
                    if Fixation.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                        # keep track of start time/frame for later
                        Fixation.frameNStart = frameN  # exact frame index
                        Fixation.tStart = t  # local t and not account for scr refresh
                        Fixation.tStartRefresh = tThisFlipGlobal  # on global time
                        win.timeOnFlip(Fixation, 'tStartRefresh')  # time at next scr refresh
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'Fixation.started')
                        # update status
                        Fixation.status = STARTED
                        Fixation.setAutoDraw(True)
                    
                    # if Fixation is active this frame...
                    if Fixation.status == STARTED:
                        # update params
                        pass
                    
                    # if Fixation is stopping this frame...
                    if Fixation.status == STARTED:
                        # is it time to stop? (based on global clock, using actual start)
                        if tThisFlipGlobal > Fixation.tStartRefresh + fixation_duration-frameTolerance:
                            # keep track of stop time/frame for later
                            Fixation.tStop = t  # not accounting for scr refresh
                            Fixation.tStopRefresh = tThisFlipGlobal  # on global time
                            Fixation.frameNStop = frameN  # exact frame index
                            # add timestamp to datafile
                            thisExp.timestampOnFlip(win, 'Fixation.stopped')
                            # update status
                            Fixation.status = FINISHED
                            Fixation.setAutoDraw(False)
                    
                    # *Stimulus* updates
                    
                    # if Stimulus is starting this frame...
                    if Stimulus.status == NOT_STARTED and Fixation.status==FINISHED:
                        # keep track of start time/frame for later
                        Stimulus.frameNStart = frameN  # exact frame index
                        Stimulus.tStart = t  # local t and not account for scr refresh
                        Stimulus.tStartRefresh = tThisFlipGlobal  # on global time
                        win.timeOnFlip(Stimulus, 'tStartRefresh')  # time at next scr refresh
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'Stimulus.started')
                        # update status
                        Stimulus.status = STARTED
                        Stimulus.setAutoDraw(True)
                    
                    # if Stimulus is active this frame...
                    if Stimulus.status == STARTED:
                        # update params
                        pass
                    
                    # if Stimulus is stopping this frame...
                    if Stimulus.status == STARTED:
                        # is it time to stop? (based on global clock, using actual start)
                        if tThisFlipGlobal > Stimulus.tStartRefresh + stimulus_duration-frameTolerance:
                            # keep track of stop time/frame for later
                            Stimulus.tStop = t  # not accounting for scr refresh
                            Stimulus.tStopRefresh = tThisFlipGlobal  # on global time
                            Stimulus.frameNStop = frameN  # exact frame index
                            # add timestamp to datafile
                            thisExp.timestampOnFlip(win, 'Stimulus.stopped')
                            # update status
                            Stimulus.status = FINISHED
                            Stimulus.setAutoDraw(False)
                    # Run 'Each Frame' code from code
                    # Send an event code with the stimulus. 1 for frequent, 2 for rare
                    if not stim_presented:
                        if Stimulus.status == STARTED:
                            stim_presented = True
                            if use_triggers:
                                if use_triggers_cpod:
                                    dev.activate_line(bitmask=event_code)
                                if use_triggers_lsl:
                                    outlet.push_sample([event_code])
                    
                    # check for quit (typically the Esc key)
                    if defaultKeyboard.getKeys(keyList=["escape"]):
                        thisExp.status = FINISHED
                    if thisExp.status == FINISHED or endExpNow:
                        endExperiment(thisExp, win=win)
                        return
                    # pause experiment here if requested
                    if thisExp.status == PAUSED:
                        pauseExperiment(
                            thisExp=thisExp, 
                            win=win, 
                            timers=[routineTimer, globalClock], 
                            currentRoutine=Oddball_Trial,
                        )
                        # skip the frame we paused on
                        continue
                    
                    # has a Component requested the Routine to end?
                    if not continueRoutine:
                        Oddball_Trial.forceEnded = routineForceEnded = True
                    # has the Routine been forcibly ended?
                    if Oddball_Trial.forceEnded or routineForceEnded:
                        break
                    # has every Component finished?
                    continueRoutine = False
                    for thisComponent in Oddball_Trial.components:
                        if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                            continueRoutine = True
                            break  # at least one component has not yet finished
                    
                    # refresh the screen
                    if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                        win.flip()
                
                # --- Ending Routine "Oddball_Trial" ---
                for thisComponent in Oddball_Trial.components:
                    if hasattr(thisComponent, "setAutoDraw"):
                        thisComponent.setAutoDraw(False)
                # store stop times for Oddball_Trial
                Oddball_Trial.tStop = globalClock.getTime(format='float')
                Oddball_Trial.tStopRefresh = tThisFlipGlobal
                thisExp.addData('Oddball_Trial.stopped', Oddball_Trial.tStop)
                # the Routine "Oddball_Trial" was not non-slip safe, so reset the non-slip timer
                routineTimer.reset()
                # mark thisOddball_trial as finished
                if hasattr(thisOddball_trial, 'status'):
                    thisOddball_trial.status = FINISHED
                # if awaiting a pause, pause now
                if oddball_trials.status == PAUSED:
                    thisExp.status = PAUSED
                    pauseExperiment(
                        thisExp=thisExp, 
                        win=win, 
                        timers=[globalClock], 
                    )
                    # once done pausing, restore running status
                    oddball_trials.status = STARTED
                thisExp.nextEntry()
                
            # completed n_trials repeats of 'oddball_trials'
            oddball_trials.status = FINISHED
            
            if thisSession is not None:
                # if running in a Session with a Liaison client, send data up to now
                thisSession.sendExperimentData()
            
            # --- Prepare to start Routine "Oddball_Response" ---
            # create an object to store info about Routine Oddball_Response
            Oddball_Response = data.Routine(
                name='Oddball_Response',
                components=[Response_Prompt_Oddball, key_oddball_response],
            )
            Oddball_Response.status = NOT_STARTED
            continueRoutine = True
            # update component parameters for each repeat
            # create starting attributes for key_oddball_response
            key_oddball_response.keys = []
            key_oddball_response.rt = []
            _key_oddball_response_allKeys = []
            # Run 'Begin Routine' code from Eyes_Open_end_marker
            # Send Eyes Open end marker
            if use_triggers:
                if use_triggers_cpod:
                    dev.activate_line(bitmask=event_codes['eyes_open_stop'])
                if use_triggers_lsl:
                    outlet.push_sample([event_codes['eyes_open_stop']])
                
            # store start times for Oddball_Response
            Oddball_Response.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
            Oddball_Response.tStart = globalClock.getTime(format='float')
            Oddball_Response.status = STARTED
            thisExp.addData('Oddball_Response.started', Oddball_Response.tStart)
            Oddball_Response.maxDuration = None
            # skip Routine Oddball_Response if its 'Skip if' condition is True
            Oddball_Response.skipped = continueRoutine and not (auto_advance)
            continueRoutine = Oddball_Response.skipped
            # keep track of which components have finished
            Oddball_ResponseComponents = Oddball_Response.components
            for thisComponent in Oddball_Response.components:
                thisComponent.tStart = None
                thisComponent.tStop = None
                thisComponent.tStartRefresh = None
                thisComponent.tStopRefresh = None
                if hasattr(thisComponent, 'status'):
                    thisComponent.status = NOT_STARTED
            # reset timers
            t = 0
            _timeToFirstFrame = win.getFutureFlipTime(clock="now")
            frameN = -1
            
            # --- Run Routine "Oddball_Response" ---
            thisExp.currentRoutine = Oddball_Response
            Oddball_Response.forceEnded = routineForceEnded = not continueRoutine
            while continueRoutine:
                # if trial has changed, end Routine now
                if hasattr(thisOddball_block, 'status') and thisOddball_block.status == STOPPING:
                    continueRoutine = False
                # get current time
                t = routineTimer.getTime()
                tThisFlip = win.getFutureFlipTime(clock=routineTimer)
                tThisFlipGlobal = win.getFutureFlipTime(clock=None)
                frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
                # update/draw components on each frame
                
                # *Response_Prompt_Oddball* updates
                
                # if Response_Prompt_Oddball is starting this frame...
                if Response_Prompt_Oddball.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                    # keep track of start time/frame for later
                    Response_Prompt_Oddball.frameNStart = frameN  # exact frame index
                    Response_Prompt_Oddball.tStart = t  # local t and not account for scr refresh
                    Response_Prompt_Oddball.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(Response_Prompt_Oddball, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'Response_Prompt_Oddball.started')
                    # update status
                    Response_Prompt_Oddball.status = STARTED
                    Response_Prompt_Oddball.setAutoDraw(True)
                
                # if Response_Prompt_Oddball is active this frame...
                if Response_Prompt_Oddball.status == STARTED:
                    # update params
                    pass
                
                # *key_oddball_response* updates
                waitOnFlip = False
                
                # if key_oddball_response is starting this frame...
                if key_oddball_response.status == NOT_STARTED and tThisFlip >= 0.1-frameTolerance:
                    # keep track of start time/frame for later
                    key_oddball_response.frameNStart = frameN  # exact frame index
                    key_oddball_response.tStart = t  # local t and not account for scr refresh
                    key_oddball_response.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(key_oddball_response, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'key_oddball_response.started')
                    # update status
                    key_oddball_response.status = STARTED
                    # keyboard checking is just starting
                    waitOnFlip = True
                    win.callOnFlip(key_oddball_response.clock.reset)  # t=0 on next screen flip
                    win.callOnFlip(key_oddball_response.clearEvents, eventType='keyboard')  # clear events on next screen flip
                if key_oddball_response.status == STARTED and not waitOnFlip:
                    theseKeys = key_oddball_response.getKeys(keyList=['1','2','3','4','5','6','7','8','9','0'], ignoreKeys=["escape"], waitRelease=False)
                    _key_oddball_response_allKeys.extend(theseKeys)
                    if len(_key_oddball_response_allKeys):
                        key_oddball_response.keys = _key_oddball_response_allKeys[-1].name  # just the last key pressed
                        key_oddball_response.rt = _key_oddball_response_allKeys[-1].rt
                        key_oddball_response.duration = _key_oddball_response_allKeys[-1].duration
                        # was this correct?
                        if (key_oddball_response.keys == str(str(np.sum(stimulus_values[runs.thisN,oddball_blocks.thisN,:]=='X')))) or (key_oddball_response.keys == str(np.sum(stimulus_values[runs.thisN,oddball_blocks.thisN,:]=='X'))):
                            key_oddball_response.corr = 1
                        else:
                            key_oddball_response.corr = 0
                        # a response ends the routine
                        continueRoutine = False
                
                # check for quit (typically the Esc key)
                if defaultKeyboard.getKeys(keyList=["escape"]):
                    thisExp.status = FINISHED
                if thisExp.status == FINISHED or endExpNow:
                    endExperiment(thisExp, win=win)
                    return
                # pause experiment here if requested
                if thisExp.status == PAUSED:
                    pauseExperiment(
                        thisExp=thisExp, 
                        win=win, 
                        timers=[routineTimer, globalClock], 
                        currentRoutine=Oddball_Response,
                    )
                    # skip the frame we paused on
                    continue
                
                # has a Component requested the Routine to end?
                if not continueRoutine:
                    Oddball_Response.forceEnded = routineForceEnded = True
                # has the Routine been forcibly ended?
                if Oddball_Response.forceEnded or routineForceEnded:
                    break
                # has every Component finished?
                continueRoutine = False
                for thisComponent in Oddball_Response.components:
                    if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                        continueRoutine = True
                        break  # at least one component has not yet finished
                
                # refresh the screen
                if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                    win.flip()
            
            # --- Ending Routine "Oddball_Response" ---
            for thisComponent in Oddball_Response.components:
                if hasattr(thisComponent, "setAutoDraw"):
                    thisComponent.setAutoDraw(False)
            # store stop times for Oddball_Response
            Oddball_Response.tStop = globalClock.getTime(format='float')
            Oddball_Response.tStopRefresh = tThisFlipGlobal
            thisExp.addData('Oddball_Response.stopped', Oddball_Response.tStop)
            # check responses
            if key_oddball_response.keys in ['', [], None]:  # No response was made
                key_oddball_response.keys = None
                # was no response the correct answer?!
                if str(str(np.sum(stimulus_values[runs.thisN,oddball_blocks.thisN,:]=='X'))).lower() == 'none':
                   key_oddball_response.corr = 1;  # correct non-response
                else:
                   key_oddball_response.corr = 0;  # failed to respond (incorrectly)
            # store data for oddball_blocks (TrialHandler)
            oddball_blocks.addData('key_oddball_response.keys',key_oddball_response.keys)
            oddball_blocks.addData('key_oddball_response.corr', key_oddball_response.corr)
            if key_oddball_response.keys != None:  # we had a response
                oddball_blocks.addData('key_oddball_response.rt', key_oddball_response.rt)
                oddball_blocks.addData('key_oddball_response.duration', key_oddball_response.duration)
            # Run 'End Routine' code from Eyes_Open_end_marker
            ## Send an event trigger corresponding with the participant response
            #try:
            #    if key_oddball_response.corr:
            #        fb_text = 'Correct!'
            #        fb_col = 'limegreen'
            #    else:
            #        fb_text = 'Incorrect'
            #        fb_col = 'red'
            #
            #
            #if use_triggers:
            #    if use_triggers_cpod:
            #        dev.activate_line(bitmask=4)
            #    if use_triggers_lsl:
            #        outlet.push_sample([4])
            # the Routine "Oddball_Response" was not non-slip safe, so reset the non-slip timer
            routineTimer.reset()
            
            # --- Prepare to start Routine "Feedback" ---
            # create an object to store info about Routine Feedback
            Feedback = data.Routine(
                name='Feedback',
                components=[fb],
            )
            Feedback.status = NOT_STARTED
            continueRoutine = True
            # update component parameters for each repeat
            # Run 'Begin Routine' code from fb_code
            # Check if the key press was correct or not.
            # This routine will need to follow another routine with a 
            # key response component in it called "key_resp" 
            # and the "store correct" option enabled. 
            # If your experiment is missing that you will 
            # not receive feedback and an error message will be displayed.
            
            # If a key response component has been added and feedback is functioning.
            # 1. remove lines 12, 13, 15, 22 and 23.
            # 2. dedent lines 16 to 21
            
            fb_text = 'no key_resp component found - look at the Std out window for info'
            fb_col = 'black'
            
            try:
                if key_oddball_response.corr:
                    fb_text = 'Correct!'
                    fb_col = 'limegreen'
                else:
                    fb_text = 'Incorrect'
                    fb_col = 'red'
            except:
                print('Make sure that you have:\n1. a routine with a keyboard component in it called "key_resp"\n 2. In the key_Resp component in the "data" tab select "Store Correct".\n in the "Correct answer" field use "$corrAns" (where corrAns is a column header in your conditions file indicating the correct key press')
            
            fb.setColor(fb_col, colorSpace='rgb')
            fb.setText(fb_text)
            # store start times for Feedback
            Feedback.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
            Feedback.tStart = globalClock.getTime(format='float')
            Feedback.status = STARTED
            thisExp.addData('Feedback.started', Feedback.tStart)
            Feedback.maxDuration = None
            # skip Routine Feedback if its 'Skip if' condition is True
            Feedback.skipped = continueRoutine and not (auto_advance)
            continueRoutine = Feedback.skipped
            # keep track of which components have finished
            FeedbackComponents = Feedback.components
            for thisComponent in Feedback.components:
                thisComponent.tStart = None
                thisComponent.tStop = None
                thisComponent.tStartRefresh = None
                thisComponent.tStopRefresh = None
                if hasattr(thisComponent, 'status'):
                    thisComponent.status = NOT_STARTED
            # reset timers
            t = 0
            _timeToFirstFrame = win.getFutureFlipTime(clock="now")
            frameN = -1
            
            # --- Run Routine "Feedback" ---
            thisExp.currentRoutine = Feedback
            Feedback.forceEnded = routineForceEnded = not continueRoutine
            while continueRoutine:
                # if trial has changed, end Routine now
                if hasattr(thisOddball_block, 'status') and thisOddball_block.status == STOPPING:
                    continueRoutine = False
                # get current time
                t = routineTimer.getTime()
                tThisFlip = win.getFutureFlipTime(clock=routineTimer)
                tThisFlipGlobal = win.getFutureFlipTime(clock=None)
                frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
                # update/draw components on each frame
                
                # *fb* updates
                
                # if fb is starting this frame...
                if fb.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                    # keep track of start time/frame for later
                    fb.frameNStart = frameN  # exact frame index
                    fb.tStart = t  # local t and not account for scr refresh
                    fb.tStartRefresh = tThisFlipGlobal  # on global time
                    win.timeOnFlip(fb, 'tStartRefresh')  # time at next scr refresh
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'fb.started')
                    # update status
                    fb.status = STARTED
                    fb.setAutoDraw(True)
                
                # if fb is active this frame...
                if fb.status == STARTED:
                    # update params
                    pass
                
                # if fb is stopping this frame...
                if fb.status == STARTED:
                    # is it time to stop? (based on global clock, using actual start)
                    if tThisFlipGlobal > fb.tStartRefresh + 1.0-frameTolerance:
                        # keep track of stop time/frame for later
                        fb.tStop = t  # not accounting for scr refresh
                        fb.tStopRefresh = tThisFlipGlobal  # on global time
                        fb.frameNStop = frameN  # exact frame index
                        # add timestamp to datafile
                        thisExp.timestampOnFlip(win, 'fb.stopped')
                        # update status
                        fb.status = FINISHED
                        fb.setAutoDraw(False)
                
                # check for quit (typically the Esc key)
                if defaultKeyboard.getKeys(keyList=["escape"]):
                    thisExp.status = FINISHED
                if thisExp.status == FINISHED or endExpNow:
                    endExperiment(thisExp, win=win)
                    return
                # pause experiment here if requested
                if thisExp.status == PAUSED:
                    pauseExperiment(
                        thisExp=thisExp, 
                        win=win, 
                        timers=[routineTimer, globalClock], 
                        currentRoutine=Feedback,
                    )
                    # skip the frame we paused on
                    continue
                
                # has a Component requested the Routine to end?
                if not continueRoutine:
                    Feedback.forceEnded = routineForceEnded = True
                # has the Routine been forcibly ended?
                if Feedback.forceEnded or routineForceEnded:
                    break
                # has every Component finished?
                continueRoutine = False
                for thisComponent in Feedback.components:
                    if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                        continueRoutine = True
                        break  # at least one component has not yet finished
                
                # refresh the screen
                if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                    win.flip()
            
            # --- Ending Routine "Feedback" ---
            for thisComponent in Feedback.components:
                if hasattr(thisComponent, "setAutoDraw"):
                    thisComponent.setAutoDraw(False)
            # store stop times for Feedback
            Feedback.tStop = globalClock.getTime(format='float')
            Feedback.tStopRefresh = tThisFlipGlobal
            thisExp.addData('Feedback.stopped', Feedback.tStop)
            
            # the Routine "Feedback" was not non-slip safe, so reset the non-slip timer
            routineTimer.reset()
            # mark thisOddball_block as finished
            if hasattr(thisOddball_block, 'status'):
                thisOddball_block.status = FINISHED
            # if awaiting a pause, pause now
            if oddball_blocks.status == PAUSED:
                thisExp.status = PAUSED
                pauseExperiment(
                    thisExp=thisExp, 
                    win=win, 
                    timers=[globalClock], 
                )
                # once done pausing, restore running status
                oddball_blocks.status = STARTED
            thisExp.nextEntry()
            
        # completed 4.0 repeats of 'oddball_blocks'
        oddball_blocks.status = FINISHED
        
        if thisSession is not None:
            # if running in a Session with a Liaison client, send data up to now
            thisSession.sendExperimentData()
        
        # --- Prepare to start Routine "Eyes_Closed_Instruction" ---
        # create an object to store info about Routine Eyes_Closed_Instruction
        Eyes_Closed_Instruction = data.Routine(
            name='Eyes_Closed_Instruction',
            components=[Instruction_EC, key_instruct],
        )
        Eyes_Closed_Instruction.status = NOT_STARTED
        continueRoutine = True
        # update component parameters for each repeat
        # create starting attributes for key_instruct
        key_instruct.keys = []
        key_instruct.rt = []
        _key_instruct_allKeys = []
        # store start times for Eyes_Closed_Instruction
        Eyes_Closed_Instruction.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
        Eyes_Closed_Instruction.tStart = globalClock.getTime(format='float')
        Eyes_Closed_Instruction.status = STARTED
        thisExp.addData('Eyes_Closed_Instruction.started', Eyes_Closed_Instruction.tStart)
        Eyes_Closed_Instruction.maxDuration = None
        # skip Routine Eyes_Closed_Instruction if its 'Skip if' condition is True
        Eyes_Closed_Instruction.skipped = continueRoutine and not (auto_advance)
        continueRoutine = Eyes_Closed_Instruction.skipped
        # keep track of which components have finished
        Eyes_Closed_InstructionComponents = Eyes_Closed_Instruction.components
        for thisComponent in Eyes_Closed_Instruction.components:
            thisComponent.tStart = None
            thisComponent.tStop = None
            thisComponent.tStartRefresh = None
            thisComponent.tStopRefresh = None
            if hasattr(thisComponent, 'status'):
                thisComponent.status = NOT_STARTED
        # reset timers
        t = 0
        _timeToFirstFrame = win.getFutureFlipTime(clock="now")
        frameN = -1
        
        # --- Run Routine "Eyes_Closed_Instruction" ---
        thisExp.currentRoutine = Eyes_Closed_Instruction
        Eyes_Closed_Instruction.forceEnded = routineForceEnded = not continueRoutine
        while continueRoutine:
            # if trial has changed, end Routine now
            if hasattr(thisRun, 'status') and thisRun.status == STOPPING:
                continueRoutine = False
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *Instruction_EC* updates
            
            # if Instruction_EC is starting this frame...
            if Instruction_EC.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                Instruction_EC.frameNStart = frameN  # exact frame index
                Instruction_EC.tStart = t  # local t and not account for scr refresh
                Instruction_EC.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(Instruction_EC, 'tStartRefresh')  # time at next scr refresh
                # update status
                Instruction_EC.status = STARTED
                Instruction_EC.setAutoDraw(True)
            
            # if Instruction_EC is active this frame...
            if Instruction_EC.status == STARTED:
                # update params
                pass
            
            # if Instruction_EC is stopping this frame...
            if Instruction_EC.status == STARTED:
                if bool(auto_advance):
                    # keep track of stop time/frame for later
                    Instruction_EC.tStop = t  # not accounting for scr refresh
                    Instruction_EC.tStopRefresh = tThisFlipGlobal  # on global time
                    Instruction_EC.frameNStop = frameN  # exact frame index
                    # update status
                    Instruction_EC.status = FINISHED
                    Instruction_EC.setAutoDraw(False)
            
            # *key_instruct* updates
            waitOnFlip = False
            
            # if key_instruct is starting this frame...
            if key_instruct.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                key_instruct.frameNStart = frameN  # exact frame index
                key_instruct.tStart = t  # local t and not account for scr refresh
                key_instruct.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(key_instruct, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'key_instruct.started')
                # update status
                key_instruct.status = STARTED
                # keyboard checking is just starting
                waitOnFlip = True
                win.callOnFlip(key_instruct.clock.reset)  # t=0 on next screen flip
                win.callOnFlip(key_instruct.clearEvents, eventType='keyboard')  # clear events on next screen flip
            
            # if key_instruct is stopping this frame...
            if key_instruct.status == STARTED:
                if bool(auto_advance):
                    # keep track of stop time/frame for later
                    key_instruct.tStop = t  # not accounting for scr refresh
                    key_instruct.tStopRefresh = tThisFlipGlobal  # on global time
                    key_instruct.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'key_instruct.stopped')
                    # update status
                    key_instruct.status = FINISHED
                    key_instruct.status = FINISHED
            if key_instruct.status == STARTED and not waitOnFlip:
                theseKeys = key_instruct.getKeys(keyList=['space'], ignoreKeys=["escape"], waitRelease=False)
                _key_instruct_allKeys.extend(theseKeys)
                if len(_key_instruct_allKeys):
                    key_instruct.keys = _key_instruct_allKeys[0].name  # just the first key pressed
                    key_instruct.rt = _key_instruct_allKeys[0].rt
                    key_instruct.duration = _key_instruct_allKeys[0].duration
                    # a response ends the routine
                    continueRoutine = False
            
            # check for quit (typically the Esc key)
            if defaultKeyboard.getKeys(keyList=["escape"]):
                thisExp.status = FINISHED
            if thisExp.status == FINISHED or endExpNow:
                endExperiment(thisExp, win=win)
                return
            # pause experiment here if requested
            if thisExp.status == PAUSED:
                pauseExperiment(
                    thisExp=thisExp, 
                    win=win, 
                    timers=[routineTimer, globalClock], 
                    currentRoutine=Eyes_Closed_Instruction,
                )
                # skip the frame we paused on
                continue
            
            # has a Component requested the Routine to end?
            if not continueRoutine:
                Eyes_Closed_Instruction.forceEnded = routineForceEnded = True
            # has the Routine been forcibly ended?
            if Eyes_Closed_Instruction.forceEnded or routineForceEnded:
                break
            # has every Component finished?
            continueRoutine = False
            for thisComponent in Eyes_Closed_Instruction.components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "Eyes_Closed_Instruction" ---
        for thisComponent in Eyes_Closed_Instruction.components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        # store stop times for Eyes_Closed_Instruction
        Eyes_Closed_Instruction.tStop = globalClock.getTime(format='float')
        Eyes_Closed_Instruction.tStopRefresh = tThisFlipGlobal
        thisExp.addData('Eyes_Closed_Instruction.stopped', Eyes_Closed_Instruction.tStop)
        # check responses
        if key_instruct.keys in ['', [], None]:  # No response was made
            key_instruct.keys = None
        runs.addData('key_instruct.keys',key_instruct.keys)
        if key_instruct.keys != None:  # we had a response
            runs.addData('key_instruct.rt', key_instruct.rt)
            runs.addData('key_instruct.duration', key_instruct.duration)
        # the Routine "Eyes_Closed_Instruction" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        
        # --- Prepare to start Routine "Eyes_Closed_Condition" ---
        # create an object to store info about Routine Eyes_Closed_Condition
        Eyes_Closed_Condition = data.Routine(
            name='Eyes_Closed_Condition',
            components=[Close_Your_Eyes, Beep],
        )
        Eyes_Closed_Condition.status = NOT_STARTED
        continueRoutine = True
        # update component parameters for each repeat
        Beep.setSound('A', secs=.3, hamming=True)
        Beep.setVolume(1.0, log=False)
        Beep.seek(0)
        # Run 'Begin Routine' code from EC_markers
        # Send Eyes Closed begin marker (13)
        if use_triggers:
            if use_triggers_cpod:
                dev.activate_line(bitmask=event_codes['eyes_closed_start'])
            if use_triggers_lsl:
                outlet.push_sample([event_codes['eyes_closed_start']])
        # Set a flag indicating that the beep hasn't happened
        beep_presented = False
        # store start times for Eyes_Closed_Condition
        Eyes_Closed_Condition.tStartRefresh = win.getFutureFlipTime(clock=globalClock)
        Eyes_Closed_Condition.tStart = globalClock.getTime(format='float')
        Eyes_Closed_Condition.status = STARTED
        thisExp.addData('Eyes_Closed_Condition.started', Eyes_Closed_Condition.tStart)
        Eyes_Closed_Condition.maxDuration = None
        # keep track of which components have finished
        Eyes_Closed_ConditionComponents = Eyes_Closed_Condition.components
        for thisComponent in Eyes_Closed_Condition.components:
            thisComponent.tStart = None
            thisComponent.tStop = None
            thisComponent.tStartRefresh = None
            thisComponent.tStopRefresh = None
            if hasattr(thisComponent, 'status'):
                thisComponent.status = NOT_STARTED
        # reset timers
        t = 0
        _timeToFirstFrame = win.getFutureFlipTime(clock="now")
        frameN = -1
        
        # --- Run Routine "Eyes_Closed_Condition" ---
        thisExp.currentRoutine = Eyes_Closed_Condition
        Eyes_Closed_Condition.forceEnded = routineForceEnded = not continueRoutine
        while continueRoutine:
            # if trial has changed, end Routine now
            if hasattr(thisRun, 'status') and thisRun.status == STOPPING:
                continueRoutine = False
            # get current time
            t = routineTimer.getTime()
            tThisFlip = win.getFutureFlipTime(clock=routineTimer)
            tThisFlipGlobal = win.getFutureFlipTime(clock=None)
            frameN = frameN + 1  # number of completed frames (so 0 is the first frame)
            # update/draw components on each frame
            
            # *Close_Your_Eyes* updates
            
            # if Close_Your_Eyes is starting this frame...
            if Close_Your_Eyes.status == NOT_STARTED and tThisFlip >= 0.0-frameTolerance:
                # keep track of start time/frame for later
                Close_Your_Eyes.frameNStart = frameN  # exact frame index
                Close_Your_Eyes.tStart = t  # local t and not account for scr refresh
                Close_Your_Eyes.tStartRefresh = tThisFlipGlobal  # on global time
                win.timeOnFlip(Close_Your_Eyes, 'tStartRefresh')  # time at next scr refresh
                # add timestamp to datafile
                thisExp.timestampOnFlip(win, 'Close_Your_Eyes.started')
                # update status
                Close_Your_Eyes.status = STARTED
                Close_Your_Eyes.setAutoDraw(True)
            
            # if Close_Your_Eyes is active this frame...
            if Close_Your_Eyes.status == STARTED:
                # update params
                pass
            
            # if Close_Your_Eyes is stopping this frame...
            if Close_Your_Eyes.status == STARTED:
                if bool(Beep.status==FINISHED):
                    # keep track of stop time/frame for later
                    Close_Your_Eyes.tStop = t  # not accounting for scr refresh
                    Close_Your_Eyes.tStopRefresh = tThisFlipGlobal  # on global time
                    Close_Your_Eyes.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.timestampOnFlip(win, 'Close_Your_Eyes.stopped')
                    # update status
                    Close_Your_Eyes.status = FINISHED
                    Close_Your_Eyes.setAutoDraw(False)
            
            # *Beep* updates
            
            # if Beep is starting this frame...
            if Beep.status == NOT_STARTED and t >= 20-frameTolerance:
                # keep track of start time/frame for later
                Beep.frameNStart = frameN  # exact frame index
                Beep.tStart = t  # local t and not account for scr refresh
                Beep.tStartRefresh = tThisFlipGlobal  # on global time
                # add timestamp to datafile
                thisExp.addData('Beep.started', t)
                # update status
                Beep.status = STARTED
                Beep.play()  # start the sound (it finishes automatically)
            
            # if Beep is stopping this frame...
            if Beep.status == STARTED:
                # is it time to stop? (based on global clock, using actual start)
                if tThisFlipGlobal > Beep.tStartRefresh + .3-frameTolerance or Beep.isFinished:
                    # keep track of stop time/frame for later
                    Beep.tStop = t  # not accounting for scr refresh
                    Beep.tStopRefresh = tThisFlipGlobal  # on global time
                    Beep.frameNStop = frameN  # exact frame index
                    # add timestamp to datafile
                    thisExp.addData('Beep.stopped', t)
                    # update status
                    Beep.status = FINISHED
                    Beep.stop()
            # Run 'Each Frame' code from EC_markers
            # Send Eyes Closed stop marker (14)
            if Beep.status == STARTED:   
                if not beep_presented:
                    if use_triggers:
                        if use_triggers_cpod:
                            dev.activate_line(bitmask=event_codes['eyes_closed_stop'])
                        if use_triggers_lsl:
                            outlet.push_sample([event_codes['eyes_closed_stop']])
                beep_presented = True
            
            
            # check for quit (typically the Esc key)
            if defaultKeyboard.getKeys(keyList=["escape"]):
                thisExp.status = FINISHED
            if thisExp.status == FINISHED or endExpNow:
                endExperiment(thisExp, win=win)
                return
            # pause experiment here if requested
            if thisExp.status == PAUSED:
                pauseExperiment(
                    thisExp=thisExp, 
                    win=win, 
                    timers=[routineTimer, globalClock], 
                    currentRoutine=Eyes_Closed_Condition,
                )
                # skip the frame we paused on
                continue
            
            # has a Component requested the Routine to end?
            if not continueRoutine:
                Eyes_Closed_Condition.forceEnded = routineForceEnded = True
            # has the Routine been forcibly ended?
            if Eyes_Closed_Condition.forceEnded or routineForceEnded:
                break
            # has every Component finished?
            continueRoutine = False
            for thisComponent in Eyes_Closed_Condition.components:
                if hasattr(thisComponent, "status") and thisComponent.status != FINISHED:
                    continueRoutine = True
                    break  # at least one component has not yet finished
            
            # refresh the screen
            if continueRoutine:  # don't flip if this routine is over or we'll get a blank screen
                win.flip()
        
        # --- Ending Routine "Eyes_Closed_Condition" ---
        for thisComponent in Eyes_Closed_Condition.components:
            if hasattr(thisComponent, "setAutoDraw"):
                thisComponent.setAutoDraw(False)
        # store stop times for Eyes_Closed_Condition
        Eyes_Closed_Condition.tStop = globalClock.getTime(format='float')
        Eyes_Closed_Condition.tStopRefresh = tThisFlipGlobal
        thisExp.addData('Eyes_Closed_Condition.stopped', Eyes_Closed_Condition.tStop)
        # the Routine "Eyes_Closed_Condition" was not non-slip safe, so reset the non-slip timer
        routineTimer.reset()
        # mark thisRun as finished
        if hasattr(thisRun, 'status'):
            thisRun.status = FINISHED
        # if awaiting a pause, pause now
        if runs.status == PAUSED:
            thisExp.status = PAUSED
            pauseExperiment(
                thisExp=thisExp, 
                win=win, 
                timers=[globalClock], 
            )
            # once done pausing, restore running status
            runs.status = STARTED
        thisExp.nextEntry()
        
    # completed n_runs repeats of 'runs'
    runs.status = FINISHED
    
    if thisSession is not None:
        # if running in a Session with a Liaison client, send data up to now
        thisSession.sendExperimentData()
    # Run 'End Experiment' code from code
    # Marker to end the experiment
    if use_triggers:
        if use_triggers_cpod:
            dev.activate_line(bitmask=event_codes['exp_stop']) # End of the experiment
        if use_triggers_lsl:
            outlet.push_sample([event_codes['exp_stop']]) # end of the experiment
    
    
    
    # mark experiment as finished
    endExperiment(thisExp, win=win)


def saveData(thisExp):
    """
    Save data from this experiment
    
    Parameters
    ==========
    thisExp : psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    """
    filename = thisExp.dataFileName
    # these shouldn't be strictly necessary (should auto-save)
    thisExp.saveAsWideText(filename + '.csv', delim='auto')
    thisExp.saveAsPickle(filename)


def endExperiment(thisExp, win=None):
    """
    End this experiment, performing final shut down operations.
    
    This function does NOT close the window or end the Python process - use `quit` for this.
    
    Parameters
    ==========
    thisExp : psychopy.data.ExperimentHandler
        Handler object for this experiment, contains the data to save and information about 
        where to save it to.
    win : psychopy.visual.Window
        Window for this experiment.
    """
    # stop any playback components
    if thisExp.currentRoutine is not None:
        for comp in thisExp.currentRoutine.getPlaybackComponents():
            comp.stop()
    if win is not None:
        # remove autodraw from all current components
        win.clearAutoDraw()
        # Flip one final time so any remaining win.callOnFlip() 
        # and win.timeOnFlip() tasks get executed
        win.flip()
    # return console logger level to WARNING
    logging.console.setLevel(logging.WARNING)
    # mark experiment handler as finished
    thisExp.status = FINISHED
    # run any 'at exit' functions
    for fcn in runAtExit:
        fcn()
    logging.flush()


def quit(thisExp, win=None, thisSession=None):
    """
    Fully quit, closing the window and ending the Python process.
    
    Parameters
    ==========
    win : psychopy.visual.Window
        Window to close.
    thisSession : psychopy.session.Session or None
        Handle of the Session object this experiment is being run from, if any.
    """
    thisExp.abort()  # or data files will save again on exit
    # make sure everything is closed down
    if win is not None:
        # Flip one final time so any remaining win.callOnFlip() 
        # and win.timeOnFlip() tasks get executed before quitting
        win.flip()
        win.close()
    logging.flush()
    if thisSession is not None:
        thisSession.stop()
    # terminate Python process
    core.quit()


# if running this experiment as a script...
if __name__ == '__main__':
    # call all functions in order
    expInfo = showExpInfoDlg(expInfo=expInfo)
    thisExp = setupData(expInfo=expInfo)
    logFile = setupLogging(filename=thisExp.dataFileName)
    win = setupWindow(expInfo=expInfo)
    setupDevices(expInfo=expInfo, thisExp=thisExp, win=win)
    run(
        expInfo=expInfo, 
        thisExp=thisExp, 
        win=win,
        globalClock='float'
    )
    saveData(thisExp=thisExp)
    quit(thisExp=thisExp, win=win)
