import mne
import pandas as pd
import numpy as np
import os
import seaborn as sn
import matplotlib.pyplot as plt

# get_ipython().run_line_magic('matplotlib', 'qt')

# mne.set_log_level(verbose=False)
############################################
# Define the plotting function
############################################
def plot_gen(h, filename):
    figManager = plt.get_current_fig_manager()
    figManager.window.showMaximized()
    h.savefig(filename, dpi=300)
    plt.close()

############################################
# Import, crop, re-reference, apply layout
############################################
filename = [x for x in os.listdir() if 'edf' in x][-1]
print(f"Analyzing {filename}")
raw = mne.io.read_raw_edf(filename, preload = False)
raw.rename_channels(lambda x: x.replace('EEG ' ,'').replace('-5Z',''))
raw.load_data().notch_filter(60)
try:
    raw.add_reference_channels('5Z')
except:
    print('Cz already exists')
try:
    raw.set_eeg_reference(['2LD', '2RD'])
    raw.drop_channels(['2LD', '2RD'])    
    print('Re-referenced to pseudo-mastoids')
except:
    print("Skipping re-referencing")
try:
    raw.crop(*[x['onset'] for x in raw.annotations if x['description'] in [' 50',' 51']])
    print('Cropped session to start and end')
except:
    print('Could not crop by start and end markers')
try:
    df_montage = pd.read_csv('WG_Net_NA-261_positions.csv', index_col=0)
    dm = mne.channels.make_dig_montage(
        ch_pos={x:df_montage.loc[x].values/1000 for x in df_montage.index if x in raw.ch_names},
        nasion=df_montage.loc['Nasion',:].values,
        lpa=df_montage.loc['LeftEar',:].values,
        rpa=df_montage.loc['RightEar',:].values,
    )
    raw.set_montage(dm)
    print('Channel positions loaded')
except:
    print('Could not load channel positions')
print('..done')

####################################################
# P300 Oddball Task
####################################################
def analyze_oddball(raw):

    ############ Analyze ############
    raw_ob = raw.copy().filter(.1,30)
    epochs_ob = mne.Epochs(
        raw_ob, events = mne.events_from_annotations(raw_ob, event_id={
            ' 1': 1,
            ' 2': 2,
        })[0], event_id = {
            'frequent':1,
            'rare':2},
        tmin = -0.2, tmax = .8, baseline = (-0.2, 0))
    
    epochs_ob.drop(epochs_ob.to_data_frame(index=['time','condition','epoch']).groupby('epoch').std().max(axis=1).sort_values(ascending=False).index[0:int(.05*len(epochs_ob))])
    evoked_ob = epochs_ob.average(by_event_type=True)
    evoked_diff = mne.combine_evoked(evoked_ob, [-1,1])
    df = pd.concat(dict(zip(['frequent','rare'], [x.to_data_frame(index='time') for x in evoked_ob])), names=['condition','time'])
    df = df.melt(ignore_index=False)
    
    ############ P300 Plots ############
    ### P300 Butterfly
    plot_gen(
        sn.relplot(df.reset_index(), kind='line', x='time', y='value',hue='condition', style='channel'),
        'P300 Butterfly.jpg',
    )
    
    ### P300 individual channels in a grid
    plot_gen(
        sn.relplot(df.reset_index(), kind='line', x='time', y='value',hue='condition', col='channel', col_wrap=8),
        'P300 Grid.jpg',
    )
    
    ### P300 colorful butterfly with topo, using MNE
    plot_gen(
        mne.combine_evoked(evoked_ob, [-1,1]).plot(),
        'P300 MNE plot.jpg',
    )

####################################################
# Eyes open / eyes closed task to show Alpha Waves
####################################################
    def analyze_alpha(raw):
    ############ Analyze ############
    df_annotations = raw.annotations.to_data_frame(time_format='timedelta').query("description in [' 50', ' 5', ' 6']")
    df_annotations['onset'] = df_annotations['onset'].dt.seconds
    df_annotations['duration'] = -df_annotations['onset'].diff(periods=-1)
    df_annotations['description'] = df_annotations['description'].replace({' 50':'eyes_open', ' 5': 'eyes_closed', ' 6': 'eyes_open'})
    df_annotations = df_annotations.dropna()
    
    raw_ec = raw.copy().filter(3,30)
    
    spectra = {}
    
    for name, group in df_annotations.groupby('description'):
        segments = raw_ec.copy().crop_by_annotations(annotations=mne.Annotations(
            onset=group['onset'].values,
            duration=group['duration'].values,
            description=group['description'].values,
        ))
        epochs = mne.concatenate_epochs(
            [mne.make_fixed_length_epochs(seg, overlap=.5) for seg in segments]
        )
    
        psd = epochs.compute_psd(method='welch', fmin=1, fmax=30)
    
        avg = psd.average()
    
        spectra[name] = pd.DataFrame(avg.get_data(),
                                     index=pd.Index(avg.ch_names, name='channel'),
                                     columns=pd.Index(avg.freqs, name='frequency', dtype=int),
                                    )
    
    df = pd.concat(spectra, names=['condition', 'channel'], axis=0).melt(ignore_index=False, value_name='power')
    df['power (log normal)'] = df.groupby(['condition','channel'])['power'].transform(lambda x: np.log(x/sum(x)))
    print('...done')
    
    ############ Alpha PSD Plots ############
    ### Alpha individual channels in a grid
    plot_gen(
        sn.relplot(df.reset_index(), kind='line', x='frequency', y='power (log normal)',hue='condition', col='channel', col_wrap=8, facet_kws={'sharey':False}),
        'Alpha Grid.jpg',
    )
    
    ### Alpha Butterfly Plot
    plot_gen(
        sn.relplot(df.reset_index(), kind='line', x='frequency', y='power (log normal)',hue='condition', style='channel', col_wrap=8, facet_kws={'sharey':False}),
        'Alpha Butterfly.jpg',
    )


####################################################
# ICA
####################################################
def ica_demo(raw):
    ica = mne.preprocessing.ICA()
    ica.fit(raw, decim=20)
    ica.plot_sources(raw)
    ica.plot_components()
    r = ica.apply(raw_ob.copy(), exclude=[2,3])
    raw.plot_sensors()

