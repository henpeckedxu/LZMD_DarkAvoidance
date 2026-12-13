#!/usr/bin/env python
# coding: utf-8

# In[114]:


import pandas as pd
from scipy.stats import fisher_exact
import numpy as np
import pingouin as pg
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.sparse import csr_matrix
import os
import scipy.stats as stats
from scipy.signal import find_peaks
from statsmodels.formula.api import ols
import statsmodels.api as sm


# ### Raw Data read and preprocess

# In[117]:


dir = '/Users/jialexu/Desktop/Project2GWAS-BehvaioralGenetics/experiments/Crispr/data/Behavior_test/EthoVisionRaw/'
metadata = pd.read_excel(dir+'metadata.xlsx',index_col=0)
metadata.head()


# In[119]:


dir = '/Users/jialexu/Desktop/Project2GWAS-BehvaioralGenetics/experiments/Crispr/data/Behavior_test/SauronRaw/'
df_test1 = pd.read_csv(dir+'20241016_DarkFlash-selected/10176.csv')
df_test1.head()


# ### Stimulus response metrics

# #### step 1. develop a function to characterize response trace for each larva at each response

# In[122]:


def peak_character(mi_trace):#df_sda_wide.iloc[i,start:end]
    acc_dpix = mi_trace.sum()
    mi_trace.index = mi_trace.index.astype(int)
    start_fm = mi_trace.index[0]
    peaks, _ = find_peaks(mi_trace)
    peaks = peaks+start_fm
    peak_mi = mi_trace.loc[peaks]
    peak_mi = peak_mi.loc[peak_mi>=3]
    mean_peak_mi = mi_trace.loc[peak_mi.index].mean()
    peak_no = peak_mi.shape[0]
    peak_fm = np.sort(np.array(peak_mi.index))
    
    
    if peak_no>0:
        first_peak_fm = peak_mi.sort_index().index[0]
        first_peak_mi = mi_trace.loc[first_peak_fm]
        latency = first_peak_fm%6000
        max_peak_mi = peak_mi.sort_values().iloc[-1]
        max_peak_fm = peak_mi.sort_values().index[-1]
        if peak_no>=2:
            peak_interval = np.diff(peak_fm).mean()
        else:
            peak_interval = np.nan
        return [acc_dpix, peak_no, mean_peak_mi, peak_interval, max_peak_fm, max_peak_mi, latency]
    else:
        return [acc_dpix, 0,np.nan,np.nan,np.nan,np.nan,np.nan]


# #### step 2. apply the function to all sample

# In[124]:


def IQR_outlier(df, column):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    upper = Q3+1.5*IQR
    lower = Q1-1.5*IQR
    return df.loc[(df[column]>lower)&(df[column]<upper)]


# In[128]:


##divide the 30min block into three 10min sessions
##create the average trace for each fish by averaging dark flash response within each session
##characterize the average trace using the function created in step 1

##vda characterization
metrics = ['acc_dpix', 'peak_no','mean_peak_dpix', 'peak_interval', 'max_peak_fm', 'max_peak_dpix', 'latency']

df_vda_fm_wide = df_test1.iloc[48:, 41:]
df_vda_peak_char={}
df_vda_avg_trace = {}
for session in range(1,4):
    df_avg = []
    for j in range(0,48):
        temp_list = []
        for i in range((session-1)*10,session*10):
            df_temp = df_vda_fm_wide.iloc[j, i*6000:(i+1)*6000]
            df_temp.index = np.arange(1,6001)
            temp_list.append(df_temp)
        df_avg.append(pd.concat(temp_list,axis=1).mean(axis=1))
    df_avg = pd.concat(df_avg, axis=1).transpose()
    df_vda_avg_trace.update({session:df_avg})
    df_res_vda = pd.DataFrame(df_avg.apply(lambda x: peak_character(x), axis=1).to_list())
    df_res_vda.columns = metrics
    df_vda_peak_char.update({session:df_res_vda})

##sda characterization
df_sda_fm_wide = df_test1.iloc[:48, 41:]
df_sda_peak_char={}
df_sda_avg_trace = {}
for session in range(1,4):
    df_avg = []
    for j in range(0,48):
        temp_list = []
        for i in range((session-1)*10,session*10):
            df_temp = df_sda_fm_wide.iloc[j, i*6000:(i+1)*6000]
            df_temp.index = np.arange(1,6001)
            temp_list.append(df_temp)
        df_avg.append(pd.concat(temp_list,axis=1).mean(axis=1))
    df_avg = pd.concat(df_avg, axis=1).transpose()
    df_sda_avg_trace.update({session:df_avg})
    df_res_sda = pd.DataFrame(df_avg.apply(lambda x: peak_character(x), axis=1).to_list())
    df_res_sda.columns = metrics
    df_sda_peak_char.update({session:df_res_sda})


# In[129]:


##create an overall mean trace by averaging all 30min traces
df_temp = df_sda_fm_wide.iloc[:, :180000].copy()
df_temp.columns = list(np.arange(1,6001))*30
df_sda_avg_all = df_temp.transpose().reset_index().groupby('index').mean().transpose()
df_temp = pd.DataFrame(df_sda_avg_all.apply(lambda x: peak_character(x), axis=1).to_list())
df_temp.columns = metrics
df_sda_peak_char.update({4:df_temp})

df_temp = df_vda_fm_wide.iloc[:, :180000].copy()
df_temp.columns = list(np.arange(1,6001))*30
df_vda_avg_all = df_temp.transpose().reset_index().groupby('index').mean().transpose()
df_temp = pd.DataFrame(df_vda_avg_all.apply(lambda x: peak_character(x), axis=1).to_list())
df_temp.columns = metrics
df_vda_peak_char.update({4:df_temp})


# #### step 3. perform Kruskal–Wallis one-way ANOVA 

# In[133]:


## save results ##
df_output = [] 
for i in range (1,5):
    df_temp = pd.concat([df_sda_peak_char[i]['acc_dpix'],df_vda_peak_char[i]['acc_dpix']])
    df_output.append(df_temp)
df_output = pd.concat(df_output,axis=1)
df_output.columns = ['Session_1', 'Session_2','Session_3', 'Overall']
df_output['Genotype'] = ['SDA']*48+['VDA']*48
output_dir = '/Users/jialexu/Desktop/Project2GWAS-BehvaioralGenetics/doc/submission_2025/Supplementary_tables/'
fn='Table S7 Behavior data of dark flash assay.xlsx'
with pd.ExcelWriter(
        output_dir+fn,
        mode="a",
        engine="openpyxl",
        if_sheet_exists="replace",
    ) as writer:
    df_output.to_excel(writer, sheet_name="Cummulative_MI", index=False)


# In[135]:


df_plot = pd.concat([df_sda_peak_char[4]['acc_dpix'],df_vda_peak_char[4]['acc_dpix']],axis=1)
df_plot.columns = ['sda', 'vda']
df_plot = df_plot.melt()
df_plot.columns = ['cat', 'mi']

import math

custom_params = {"axes.spines.right": False, "axes.spines.top": False,
                 "xtick.labelsize":8,"ytick.labelsize":8,}
sns.set_style("white",rc=custom_params)
f, ax = plt.subplots(1,1, figsize=(4,6))

g = sns.boxplot(
    data=df_plot, 
    x='cat', 
    y='mi', 
    ax=ax,
    palette=['#db4646','#37B0ED'],
    fill = True,
    showfliers=False
)

g = sns.stripplot(
    data=df_plot, 
    x='cat', 
    y='mi', 
    palette=['#A8A8A4','#A8A8A4'],
    size=4,
    ax=ax,
    dodge=False
)

g.set_xlabel('')
g.set_xticklabels(g.get_xticklabels(), fontsize=30)
g.set_ylabel('')
g.set_ylim(-1000, 33000)
g.set_yticks(np.arange(0,40001,10000))
g.set_yticklabels(np.arange(0,41,10), fontsize=30)

plt.show()


# In[139]:


## statistical test between SDA and VDA for overall activity ##
df_kw_all_session = []
for session in range(1,5):
    df_res_sda = df_sda_peak_char[session]
    df_res_vda = df_vda_peak_char[session]
    df_test_session = []
    for param in metrics:
        #step 1. prepare a long-format dataset for comparison for each parameter
        ##outliers were removed based on IQR
        df_comp = pd.concat([IQR_outlier(df_res_sda, param)[param], 
                             IQR_outlier(df_res_vda, param)[param]],axis=1)
        df_comp.columns = ['sda', 'vda']
        #df_comp = df_comp.melt()
        #df_comp.columns = ['treatment', 'value']
        #step 2. perform KW anova
        #test_res = pg.kruskal(data=df_comp, dv='value', between='treatment')
        test_res = pg.ttest(df_comp['sda'], df_comp['vda'], paired=False)
        df_test_session.append(test_res)
    df_test_session = pd.concat(df_test_session)
    df_test_session.index = metrics
    df_test_session['median_diff'] = df_res_sda.median()-df_res_vda.median()
    df_test_session = df_test_session[['p_val', 'median_diff']]
    df_test_session.columns = str(session)+'_'+df_test_session.columns
    df_kw_all_session.append(df_test_session)
df_kw_all_session = pd.concat(df_kw_all_session,axis=1)
df_kw_all_session


# #### step 4. combine p-values

# In[143]:


df_plot_p = []
for session in range(1,5):
    plot_p = df_kw_all_session[str(session)+'_p_val'].apply(lambda x: min(x, 0.05))*df_kw_all_session[str(session)+'_median_diff'].apply(lambda x: 1 if x>0 else -1)
    df_plot_p.append(plot_p)
df_plot_p = pd.concat(df_plot_p,axis=1)
df_plot_p.columns = [1,2,3,4]
df_plot_p


# In[29]:


##visualize p-value##
sns.set_style("dark")
f, ax = plt.subplots(1,1,figsize=(4,6))
temp = sns.color_palette("YlOrBr_r", n_colors=50).as_hex()
temp1 = temp[10:40]
temp = sns.color_palette("Blues", n_colors=50).as_hex()
temp2 = temp[10:40]
colormap = temp1+temp2
df_plot = df_plot_p.copy()
df_plot = df_plot.loc[~df_plot.index.isin(['max_peak_fm'])]
g = sns.heatmap(df_plot,cmap=sns.color_palette(palette=colormap, as_cmap=True),
                vmin = -0.049, vmax=0.049,linewidths=0.5, 
                cbar=False, mask=abs(df_plot)>=0.05,center = 0,linecolor='grey',ax=ax)
g.set_facecolor("black")
g.set_yticklabels('')
g.set_xticklabels('')
plt.show()


# #### step 5. visualize response trace of three sessions individually

# In[74]:


df_output = pd.concat([df_sda_avg_all, df_vda_avg_all],axis=0)
df_output['Genotype'] = ['SDA']*48+['VDA']*48
output_dir = '/Users/jialexu/Desktop/Project2GWAS-BehvaioralGenetics/doc/submission_2025/Supplementary_tables/'
fn='Table S7 Behavior data of dark flash assay.xlsx'
with pd.ExcelWriter(
        output_dir+fn,
        mode="a",
        engine="openpyxl",
        if_sheet_exists="replace",
    ) as writer:
    df_output.to_excel(writer, sheet_name="MI per frame", index=False)


# In[146]:


##plot mean trace##
custom_params = {"axes.spines.right": True, "axes.spines.top": True,
                 "xtick.labelsize":15,"ytick.labelsize":15,}
sns.set_theme(style="whitegrid", rc=custom_params)

f, ax = plt.subplots(1,1, figsize=(8,10),sharey=True)

df_plot_sda = df_sda_avg_all.iloc[:, :500].melt()
df_plot_sda.columns = ['tp', 'mi']
g=sns.lineplot(df_plot_sda,x="tp", y="mi",errorbar=('ci', 95), color ='#db4646',ax=ax)

df_plot_vda = df_vda_avg_all.iloc[:, :500].melt()
df_plot_vda.columns = ['tp', 'mi']
g=sns.lineplot(df_plot_vda,x="tp", y="mi",errorbar=('ci', 95), color ='#37B0ED', ax=ax)
ymax = 25
g.set_ylim(-1,ymax+1)
g.set_yticks(np.arange(0, ymax+1, 5))
g.set_yticklabels(np.arange(0, ymax+1, 5).astype(int), fontsize=40)
g.set_xlabel('')
g.set_ylabel('')
xmin = 0
xmax = 500
g.set_xlim(xmin-(xmax-xmin)*0.01,xmax+(xmax-xmin)*0.01)
g.set_xticks(np.arange(xmin, xmax+(xmax-xmin)*0.01, 100))
g.set_xticklabels(np.arange(xmin, xmax+(xmax-xmin)*0.01, 100).astype(int),fontsize=40)
plt.show()


# In[148]:


##plot individual trace##

custom_params = {"axes.spines.right": True, "axes.spines.top": True,
                 "xtick.labelsize":15,"ytick.labelsize":15,}
sns.set_theme(style="whitegrid", rc=custom_params)

f, ax = plt.subplots(1,3, figsize=(12,9),sharey=True)
for i in [1,2,3]:
    df_temp = df_sda_avg_trace[i].iloc[:, :500].melt()
    df_temp.columns = ['tp', 'mi']
    g=sns.lineplot(df_temp,x="tp", y="mi",errorbar=('ci', 95), color ='#db4646',ax=ax[[1,2,3].index(i)])
    
    df_temp = df_vda_avg_trace[i].iloc[:, :500].melt()
    df_temp.columns = ['tp', 'mi']
    g=sns.lineplot(df_temp,x="tp", y="mi",errorbar=('ci', 95), color ='#37B0ED',ax=ax[[1,2,3].index(i)])

    
    ymax = 25
    g.set_ylim(-1,ymax+1)
    g.set_yticks(np.arange(0, ymax+1, 5))
    g.set_yticklabels(np.arange(0, ymax+1, 5).astype(int),fontsize=30)
    g.set_xlabel('')
    g.set_ylabel('')
    xmin = 0
    xmax = 500
    g.set_xlim(xmin-(xmax-xmin)*0.01,xmax+(xmax-xmin)*0.01)
    g.set_xticks(np.arange(xmin, xmax+(xmax-xmin)*0.01, 100))
    #g.set_xticklabels(np.arange(xmin, xmax+(xmax-xmin)*0.01, 100).astype(int),fontsize=30)
    g.set_xticklabels('')


plt.show()


# In[100]:


## statistical test between session 1 and session 3 within each cohort ##
df_res_sda = []
df_res_vda = []
sda_hab_median_diff = []
vda_hab_median_diff = []
for param in metrics:
    df_temp = pd.concat([df_sda_peak_char[1][param], df_sda_peak_char[3][param]],axis=1)
    df_temp.columns = ['1','3']
    sda_hab_median_diff.append(df_temp['3'].median()-df_temp['1'].median())
    #df_temp = df_temp.melt()
    res_temp = pg.ttest(df_temp['1'], df_temp['3'], paired=True)
    #res_temp = pg.kruskal(data = df_temp, dv='value' ,between='variable')
    df_res_sda.append(res_temp)

    df_temp = pd.concat([df_vda_peak_char[1][param], df_vda_peak_char[3][param]],axis=1)
    df_temp.columns = ['1','3']
    vda_hab_median_diff.append(df_temp['3'].median()-df_temp['1'].median())
    res_temp = pg.ttest(df_temp['1'], df_temp['3'], paired=True)
    df_res_vda.append(res_temp)

df_res_sda = pd.concat(df_res_sda)
df_res_sda.index=metrics
df_res_sda['cat']='sda'
df_res_vda = pd.concat(df_res_vda)
df_res_vda['cat']='vda'
df_res_vda.index=metrics
df_hab_pval = pd.concat([df_res_sda['p_val'],df_res_vda['p_val']],axis=1)
df_hab_pval.columns = ['SDA', 'VDA']
df_hab_median_diff = pd.DataFrame({'SDA':sda_hab_median_diff, 'VDA':vda_hab_median_diff})
df_hab_median_diff.index= metrics
df_hab_pval


# In[106]:


## statistical test between session 1 and session 2 within each cohort ##
df_res_sda = []
df_res_vda = []
sda_hab_median_diff = []
vda_hab_median_diff = []
for param in metrics:
    df_temp = pd.concat([df_sda_peak_char[1][param], df_sda_peak_char[2][param]],axis=1)
    df_temp.columns = ['1','2']
    sda_hab_median_diff.append(df_temp['2'].median()-df_temp['1'].median())
    #df_temp = df_temp.melt()
    res_temp = pg.ttest(df_temp['1'], df_temp['2'], paired=True)
    #res_temp = pg.kruskal(data = df_temp, dv='value' ,between='variable')
    df_res_sda.append(res_temp)

    df_temp = pd.concat([df_vda_peak_char[1][param], df_vda_peak_char[2][param]],axis=1)
    df_temp.columns = ['1','2']
    vda_hab_median_diff.append(df_temp['2'].median()-df_temp['1'].median())
    res_temp = pg.ttest(df_temp['1'], df_temp['2'], paired=True)
    df_res_vda.append(res_temp)

df_res_sda = pd.concat(df_res_sda)
df_res_sda.index=metrics
df_res_sda['cat']='sda'
df_res_vda = pd.concat(df_res_vda)
df_res_vda['cat']='vda'
df_res_vda.index=metrics
df_hab_pval = pd.concat([df_res_sda['p_val'],df_res_vda['p_val']],axis=1)
df_hab_pval.columns = ['SDA', 'VDA']
df_hab_median_diff = pd.DataFrame({'SDA':sda_hab_median_diff, 'VDA':vda_hab_median_diff})
df_hab_median_diff.index= metrics
df_hab_pval


# In[108]:


## statistical test between session 2 and session 3 within each cohort ##
df_res_sda = []
df_res_vda = []
sda_hab_median_diff = []
vda_hab_median_diff = []
for param in metrics:
    df_temp = pd.concat([df_sda_peak_char[2][param], df_sda_peak_char[3][param]],axis=1)
    df_temp.columns = ['1','2']
    sda_hab_median_diff.append(df_temp['2'].median()-df_temp['1'].median())
    #df_temp = df_temp.melt()
    res_temp = pg.ttest(df_temp['1'], df_temp['2'], paired=True)
    #res_temp = pg.kruskal(data = df_temp, dv='value' ,between='variable')
    df_res_sda.append(res_temp)

    df_temp = pd.concat([df_vda_peak_char[2][param], df_vda_peak_char[3][param]],axis=1)
    df_temp.columns = ['1','2']
    vda_hab_median_diff.append(df_temp['2'].median()-df_temp['1'].median())
    res_temp = pg.ttest(df_temp['1'], df_temp['2'], paired=True)
    df_res_vda.append(res_temp)

df_res_sda = pd.concat(df_res_sda)
df_res_sda.index=metrics
df_res_sda['cat']='sda'
df_res_vda = pd.concat(df_res_vda)
df_res_vda['cat']='vda'
df_res_vda.index=metrics
df_hab_pval = pd.concat([df_res_sda['p_val'],df_res_vda['p_val']],axis=1)
df_hab_pval.columns = ['SDA', 'VDA']
df_hab_median_diff = pd.DataFrame({'SDA':sda_hab_median_diff, 'VDA':vda_hab_median_diff})
df_hab_median_diff.index= metrics
df_hab_pval


# In[150]:


## box plot of activities across three sessions grouped by cohort ##

import math
def IQR_outlier(df, column):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    upper = Q3+1.5*IQR
    lower = Q1-1.5*IQR
    return df.loc[(df[column]>lower)&(df[column]<upper)]
    
param = metrics[0]

df_early = df_sda_peak_char[1]
df_mid = df_sda_peak_char[2]
df_late = df_sda_peak_char[3]
df_early['session']='1'
df_early = IQR_outlier(df_early, param)
df_mid['session']='2'
df_mid = IQR_outlier(df_mid, param)
df_late['session']='3'
df_late = IQR_outlier(df_late, param)
df_plot_sda = pd.concat([df_early[[param, 'session']], df_mid[[param, 'session']], df_late[[param, 'session']]],axis=0)
df_plot_sda['treatment']='sda'

df_early = df_vda_peak_char[1]
df_mid = df_vda_peak_char[2]
df_late = df_vda_peak_char[3]
df_early['session']='1'
df_early = IQR_outlier(df_early, param)
df_mid['session']='2'
df_mid = IQR_outlier(df_mid, param)
df_late['session']='3'
df_late = IQR_outlier(df_late, param)
df_plot_vda = pd.concat([df_early[[param, 'session']],df_mid[[param, 'session']], df_late[[param, 'session']]],axis=0)
df_plot_vda['treatment']='vda'
df_plot = pd.concat([df_plot_sda, df_plot_vda])

custom_params = {"axes.spines.right": False, "axes.spines.top": False,
                 "xtick.labelsize":8,"ytick.labelsize":8,}
sns.set_style("white",rc=custom_params)
f, ax = plt.subplots(1,1, figsize=(5.6,8.5))

g = sns.boxplot(
    data=df_plot, 
    x='treatment', 
    y=param, 
    hue='session',
    ax=ax,
    palette=['#db4646','#37B0ED'],
    fill = True,
    showfliers=False
)

g = sns.stripplot(
    data=df_plot, 
    x='treatment', 
    y=param, 
    hue='session',
    palette=['#A8A8A4','#A8A8A4'],
    size=4,
    ax=ax,
    dodge=True
)
magnitude= 10**round(math.log(df_plot[param].max(),10))
ymax= magnitude*(df_plot[param].max()//magnitude+1)
if ymax//magnitude<3:
    stepsize = magnitude/2
else:
    stepsize = magnitude
g.set_xlabel('')
g.set_ylabel('')
stepsize = stepsize/5
ymax = 40000
g.set_ylim((magnitude/30)*(-1), ymax*1.05)
g.set_yticks(np.arange(0,ymax*1.05,stepsize))
if magnitude>=1e4:
    g.set_yticklabels((np.arange(0,ymax*1.05,stepsize)/1e3).astype(int), fontsize=30)
else:
    g.set_yticklabels(np.arange(0,ymax*1.05,stepsize).astype(int), fontsize=30)
g.set_xticklabels(g.get_xticklabels(), fontsize=30)
plt.legend().remove()

ax.patches[0].set_facecolor('#F9C8C8')
ax.patches[2].set_facecolor('#F63C4C')
ax.patches[4].set_facecolor('#D92E92')
ax.patches[1].set_facecolor('#E6FBFA')
ax.patches[3].set_facecolor('#74CEF7')
ax.patches[5].set_facecolor('#748CF7')
plt.show()

