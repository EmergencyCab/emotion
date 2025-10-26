"""
Office Emotion Analytics - Improved Visualization Suite
========================================================
Cleaner, prettier visualizations focused on actual data
"""

import json
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import numpy as np
from datetime import datetime
from pathlib import Path
import seaborn as sns

# Set beautiful style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("Set2")


class OfficeEmotionAnalytics:
    """Transform emotion detection data into workplace insights"""
    
    def __init__(self, json_file):
        """Load emotion data from JSON export"""
        with open(json_file, 'r') as f:
            self.data = json.load(f)
        
        # Convert to DataFrame
        self.df = pd.DataFrame(self.data['segments'])
        self.df['start'] = pd.to_datetime(self.df['start'])
        self.df['end'] = pd.to_datetime(self.df['end'])
        self.df['duration'] = self.df['duration'].astype(float)
        
        # Calculate time from session start
        session_start = self.df['start'].min()
        self.df['minutes_elapsed'] = (self.df['start'] - session_start).dt.total_seconds() / 60
        
        # Better colors - more professional
        self.emotion_colors = {
            'happy': '#FFD700',      # Gold
            'neutral': '#A9A9A9',    # Gray
            'sad': '#4169E1',        # Royal Blue
            'angry': '#DC143C',      # Crimson
            'surprise': '#00CED1',   # Turquoise
            'fear': '#9370DB',       # Purple
            'disgust': '#32CD32'     # Lime Green
        }
        
        print(f"✓ Loaded {len(self.df)} emotion segments")
        print(f"✓ Session duration: {self.data['total_duration']/60:.1f} minutes")
        print(f"✓ Emotions detected: {', '.join(self.df['emotion'].unique())}")
    
    def create_dashboard(self, output_file='slide1_dashboard.png'):
        """Create main dashboard - Slide 1"""
        fig = plt.figure(figsize=(20, 12))
        gs = GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.3)
        
        # Title
        fig.suptitle('Office Emotion Analytics Dashboard\nReal-Time Workplace Insights', 
                     fontsize=24, fontweight='bold', y=0.98)
        
        # 1. Timeline (spans 2 columns)
        ax1 = fig.add_subplot(gs[0, :2])
        self._plot_timeline(ax1)
        
        # 2. Distribution pie chart
        ax2 = fig.add_subplot(gs[0, 2])
        self._plot_distribution(ax2)
        
        # 3. Productivity over time
        ax3 = fig.add_subplot(gs[1, 0])
        self._plot_productivity(ax3)
        
        # 4. Emotion frequency
        ax4 = fig.add_subplot(gs[1, 1])
        self._plot_emotion_frequency(ax4)
        
        # 5. Transition analysis
        ax5 = fig.add_subplot(gs[1, 2])
        self._plot_transitions(ax5)
        
        # 6. Key insights (spans full width)
        ax6 = fig.add_subplot(gs[2, :])
        self._plot_insights(ax6)
        
        plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"✓ Dashboard saved: {output_file}")
        plt.close()
    
    def _plot_timeline(self, ax):
        """Clean emotion timeline"""
        y_pos = 0.5
        
        for _, segment in self.df.iterrows():
            start_min = segment['minutes_elapsed']
            duration_min = segment['duration'] / 60
            color = self.emotion_colors.get(segment['emotion'], '#808080')
            
            ax.barh(y_pos, duration_min, left=start_min, height=0.8, 
                   color=color, edgecolor='black', linewidth=2, alpha=0.9)
        
        ax.set_xlabel('Time (minutes)', fontsize=14, fontweight='bold')
        ax.set_title('Emotional State Timeline', fontsize=16, fontweight='bold', pad=15)
        ax.set_ylim(0, 1)
        ax.set_yticks([])
        ax.grid(axis='x', alpha=0.3, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(False)
    
    def _plot_distribution(self, ax):
        """Emotion distribution pie chart"""
        emotion_totals = self.df.groupby('emotion')['duration'].sum()
        colors = [self.emotion_colors.get(e, '#808080') for e in emotion_totals.index]
        
        wedges, texts, autotexts = ax.pie(
            emotion_totals, 
            labels=[e.title() for e in emotion_totals.index],
            autopct='%1.1f%%', 
            colors=colors,
            startangle=90, 
            textprops={'fontsize': 11, 'weight': 'bold'},
            pctdistance=0.85
        )
        
        for autotext in autotexts:
            autotext.set_color('white')
            autotext.set_fontsize(10)
        
        ax.set_title('Emotion Distribution', fontsize=16, fontweight='bold', pad=15)
    
    def _plot_productivity(self, ax):
        """Productivity score visualization"""
        # Productivity scoring
        productivity_map = {
            'happy': 1.0,
            'neutral': 0.75,
            'surprise': 0.6,
            'sad': 0.4,
            'angry': 0.3,
            'fear': 0.3,
            'disgust': 0.4
        }
        
        self.df['productivity'] = self.df['emotion'].map(productivity_map)
        
        # Calculate cumulative productivity
        cumulative_prod = []
        time_points = []
        cumulative_sum = 0
        
        for _, row in self.df.iterrows():
            time_points.append(row['minutes_elapsed'])
            cumulative_sum += row['productivity'] * row['duration']
            cumulative_prod.append(cumulative_sum / ((row['minutes_elapsed'] * 60) + row['duration']))
        
        ax.plot(time_points, cumulative_prod, 
               linewidth=3, color='#2E86AB', marker='o', markersize=8, alpha=0.8)
        ax.fill_between(time_points, cumulative_prod, alpha=0.2, color='#2E86AB')
        
        # Reference line
        avg_prod = np.mean(cumulative_prod) if cumulative_prod else 0.5
        ax.axhline(avg_prod, color='green', linestyle='--', alpha=0.6, linewidth=2,
                  label=f'Average: {avg_prod:.2f}')
        
        ax.set_xlabel('Time (minutes)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Productivity Score', fontsize=12, fontweight='bold')
        ax.set_title('Productivity Over Time', fontsize=14, fontweight='bold', pad=10)
        ax.set_ylim(0, 1.1)
        ax.legend(loc='upper right', fontsize=10)
        ax.grid(alpha=0.3, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    
    def _plot_emotion_frequency(self, ax):
        """Emotion occurrence frequency"""
        emotion_counts = self.df['emotion'].value_counts()
        colors = [self.emotion_colors.get(e, '#808080') for e in emotion_counts.index]
        
        bars = ax.bar(range(len(emotion_counts)), emotion_counts.values, 
                     color=colors, edgecolor='black', linewidth=2, alpha=0.9)
        
        ax.set_xticks(range(len(emotion_counts)))
        ax.set_xticklabels([e.title() for e in emotion_counts.index], 
                          rotation=45, ha='right', fontsize=10)
        ax.set_ylabel('Frequency', fontsize=12, fontweight='bold')
        ax.set_title('Emotion Occurrence Count', fontsize=14, fontweight='bold', pad=10)
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height)}',
                   ha='center', va='bottom', fontweight='bold', fontsize=10)
    
    def _plot_transitions(self, ax):
        """Top emotion transitions"""
        transitions = []
        for i in range(len(self.df) - 1):
            from_emotion = self.df.iloc[i]['emotion']
            to_emotion = self.df.iloc[i + 1]['emotion']
            if from_emotion != to_emotion:
                transitions.append(f"{from_emotion.title()}\n→\n{to_emotion.title()}")
        
        if not transitions:
            ax.text(0.5, 0.5, 'No transitions\ndetected', ha='center', va='center',
                   fontsize=14, fontweight='bold')
            ax.set_title('Emotion Transitions', fontsize=14, fontweight='bold')
            ax.axis('off')
            return
        
        from collections import Counter
        transition_counts = Counter(transitions)
        top_5 = transition_counts.most_common(5)
        
        labels = [t[0] for t in top_5]
        counts = [t[1] for t in top_5]
        
        bars = ax.barh(labels, counts, color='#FF6B6B', edgecolor='black', 
                      linewidth=2, alpha=0.8)
        
        # Add value labels
        for bar, count in zip(bars, counts):
            width = bar.get_width()
            ax.text(width + 0.1, bar.get_y() + bar.get_height()/2, 
                   f'{count}', ha='left', va='center', fontweight='bold', fontsize=10)
        
        ax.set_xlabel('Frequency', fontsize=12, fontweight='bold')
        ax.set_title('Top Emotion Transitions', fontsize=14, fontweight='bold', pad=10)
        ax.grid(axis='x', alpha=0.3, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    
    def _plot_insights(self, ax):
        """Display key insights and metrics"""
        ax.axis('off')
        
        # Calculate metrics
        total_duration = self.data['total_duration']
        dominant_emotion = self.data['statistics']['dominant_emotion']
        
        # Well-being score
        positive_emotions = ['happy', 'neutral', 'surprise']
        positive_time = self.df[self.df['emotion'].isin(positive_emotions)]['duration'].sum()
        wellbeing_score = (positive_time / total_duration) * 100
        
        # Stress level
        stress_emotions = ['angry', 'fear', 'sad']
        stress_time = self.df[self.df['emotion'].isin(stress_emotions)]['duration'].sum()
        stress_level = (stress_time / total_duration) * 100
        
        # Average segment duration
        avg_segment = self.df['duration'].mean()
        
        # Number of transitions
        num_transitions = len(self.df) - 1
        
        # Create formatted text
        insights_text = f"""
KEY INSIGHTS & METRICS

Session Overview:
  • Duration: {total_duration:.1f} seconds ({total_duration/60:.1f} minutes)
  • Total Segments: {len(self.df)}
  • Transitions: {num_transitions}
  • Emotions Detected: {len(self.df['emotion'].unique())}

Emotional Wellness:
  • Well-being Score: {wellbeing_score:.1f}% {"(Excellent)" if wellbeing_score > 70 else "(Good)" if wellbeing_score > 50 else "(Needs Attention)"}
  • Dominant State: {dominant_emotion.title()} ({self.data['statistics']['emotion_percentages'][dominant_emotion]:.1f}% of time)
  • Stress Level: {stress_level:.1f}% {"(Low)" if stress_level < 20 else "(Moderate)" if stress_level < 40 else "(High)"}

Performance Metrics:
  • Average State Duration: {avg_segment:.1f} seconds
  • Emotional Stability: {"High" if avg_segment > 5 else "Medium" if avg_segment > 2 else "Low"}
  • Transition Rate: {(num_transitions / (total_duration / 60)):.1f} per minute

Recommendations:
  • {"Great emotional balance! Maintain current practices." if wellbeing_score > 70 else "Consider breaks and stress management activities."}
  • {"Focus periods are stable." if avg_segment > 3 else "Reduce distractions to improve focus."}
        """
        
        ax.text(0.5, 0.5, insights_text, transform=ax.transAxes,
               fontsize=13, verticalalignment='center', horizontalalignment='center',
               fontfamily='monospace',
               bbox=dict(boxstyle='round,pad=1', facecolor='#E8F4F8', 
                        edgecolor='#2E86AB', linewidth=3, alpha=0.9))
    
    def create_meeting_analysis(self, output_file='slide2_meeting_analysis.png'):
        """Create meeting-focused analysis - Slide 2"""
        fig = plt.figure(figsize=(20, 10))
        gs = GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3)
        
        fig.suptitle('Meeting Emotion Analysis\nUnderstanding Team Dynamics & Engagement', 
                     fontsize=22, fontweight='bold', y=0.98)
        
        # 1. Meeting timeline
        ax1 = fig.add_subplot(gs[0, :])
        self._plot_meeting_timeline(ax1)
        
        # 2. Engagement curve
        ax2 = fig.add_subplot(gs[1, 0])
        self._plot_engagement_curve(ax2)
        
        # 3. Meeting metrics
        ax3 = fig.add_subplot(gs[1, 1])
        self._plot_meeting_metrics(ax3)
        
        plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"✓ Meeting analysis saved: {output_file}")
        plt.close()
    
    def _plot_meeting_timeline(self, ax):
        """Enhanced meeting timeline"""
        for _, segment in self.df.iterrows():
            start_min = segment['minutes_elapsed']
            duration_min = segment['duration'] / 60
            color = self.emotion_colors.get(segment['emotion'], '#808080')
            emotion = segment['emotion']
            
            bar = ax.barh(emotion, duration_min, left=start_min, 
                         color=color, edgecolor='black', linewidth=1.5, alpha=0.85)
        
        ax.set_xlabel('Time (minutes)', fontsize=14, fontweight='bold')
        ax.set_ylabel('Emotion', fontsize=14, fontweight='bold')
        ax.set_title('Emotional Flow Timeline', fontsize=16, fontweight='bold', pad=15)
        ax.grid(axis='x', alpha=0.3, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    
    def _plot_engagement_curve(self, ax):
        """Calculate engagement over time"""
        engagement_map = {
            'happy': 5,
            'surprise': 4,
            'neutral': 3,
            'sad': 2,
            'angry': 2,
            'fear': 1,
            'disgust': 2
        }
        
        self.df['engagement'] = self.df['emotion'].map(engagement_map)
        
        ax.plot(self.df['minutes_elapsed'], self.df['engagement'], 
               linewidth=3, color='#E63946', marker='o', markersize=10, alpha=0.8)
        ax.fill_between(self.df['minutes_elapsed'], self.df['engagement'], 
                        alpha=0.3, color='#E63946')
        
        # Target line
        ax.axhline(3.5, color='green', linestyle='--', alpha=0.6, 
                  linewidth=2, label='Target Engagement')
        
        ax.set_xlabel('Time (minutes)', fontsize=13, fontweight='bold')
        ax.set_ylabel('Engagement Score (1-5)', fontsize=13, fontweight='bold')
        ax.set_title('Engagement Level Over Time', fontsize=15, fontweight='bold', pad=10)
        ax.set_ylim(0, 6)
        ax.legend(fontsize=11)
        ax.grid(alpha=0.3, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    
    def _plot_meeting_metrics(self, ax):
        """Meeting effectiveness metrics"""
        ax.axis('off')
        
        # Calculate metrics
        positive_emotions = ['happy', 'surprise', 'neutral']
        positive_time = self.df[self.df['emotion'].isin(positive_emotions)]['duration'].sum()
        effectiveness = (positive_time / self.data['total_duration']) * 100
        
        avg_engagement = self.df['engagement'].mean()
        
        metrics_text = f"""
MEETING EFFECTIVENESS REPORT

Overall Rating: {effectiveness:.0f}/100

Performance Metrics:
  • Positive Emotions: {effectiveness:.1f}%
  • Average Engagement: {avg_engagement:.1f}/5.0
  • Session Duration: {self.data['total_duration']/60:.1f} minutes
  
Emotional Breakdown:
  • Emotional States: {len(self.df['emotion'].unique())}
  • Total Transitions: {len(self.df) - 1}
  • Most Frequent: {self.data['statistics']['dominant_emotion'].title()}

Grade: {"A+" if effectiveness > 85 else "A" if effectiveness > 75 else "B+" if effectiveness > 65 else "B" if effectiveness > 55 else "C"}

Key Insights:
  • {"Highly engaged session!" if effectiveness > 75 else "Good participation levels." if effectiveness > 60 else "Room for improvement."}
  • {"Excellent emotional balance" if avg_engagement > 3.5 else "Decent engagement" if avg_engagement > 2.5 else "Consider more interactive elements"}
  • Duration: {"Optimal length" if self.data['total_duration'] < 180 else "Consider shorter sessions"}
        """
        
        ax.text(0.5, 0.5, metrics_text, transform=ax.transAxes,
               fontsize=13, verticalalignment='center', horizontalalignment='center',
               fontfamily='monospace',
               bbox=dict(boxstyle='round,pad=1', facecolor='#FFF9E6', 
                        edgecolor='#E63946', linewidth=3, alpha=0.9))
    
    def create_productivity_report(self, output_file='slide3_productivity_report.png'):
        """Create productivity analysis - Slide 3"""
        fig = plt.figure(figsize=(20, 10))
        gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)
        
        fig.suptitle('Productivity Analysis Report\nData-Driven Workplace Optimization', 
                     fontsize=22, fontweight='bold', y=0.98)
        
        # 1. Detailed timeline (spans 2 columns)
        ax1 = fig.add_subplot(gs[0, :2])
        self._plot_detailed_timeline(ax1)
        
        # 2. Focus time distribution
        ax2 = fig.add_subplot(gs[0, 2])
        self._plot_focus_distribution(ax2)
        
        # 3. Duration by emotion
        ax3 = fig.add_subplot(gs[1, 0])
        self._plot_duration_by_emotion(ax3)
        
        # 4. Stability analysis
        ax4 = fig.add_subplot(gs[1, 1])
        self._plot_stability_analysis(ax4)
        
        # 5. Action recommendations
        ax5 = fig.add_subplot(gs[1, 2])
        self._plot_recommendations(ax5)
        
        plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"✓ Productivity report saved: {output_file}")
        plt.close()
    
    def _plot_detailed_timeline(self, ax):
        """Detailed stacked timeline"""
        for _, segment in self.df.iterrows():
            start_min = segment['minutes_elapsed']
            duration_min = segment['duration'] / 60
            color = self.emotion_colors.get(segment['emotion'], '#808080')
            emotion = segment['emotion']
            
            ax.barh(emotion, duration_min, left=start_min, 
                   color=color, edgecolor='black', linewidth=1.5, alpha=0.85)
        
        ax.set_xlabel('Time (minutes)', fontsize=13, fontweight='bold')
        ax.set_ylabel('Emotion Type', fontsize=13, fontweight='bold')
        ax.set_title('Complete Emotion Distribution Over Time', fontsize=15, fontweight='bold', pad=10)
        ax.grid(axis='x', alpha=0.3, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    
    def _plot_focus_distribution(self, ax):
        """Focus period histogram"""
        focus_emotions = ['happy', 'neutral']
        focus_durations = self.df[self.df['emotion'].isin(focus_emotions)]['duration'].values
        
        if len(focus_durations) == 0:
            focus_durations = [0]
        
        ax.hist(focus_durations, bins=min(10, len(focus_durations)), 
               color='#2A9D8F', edgecolor='black', linewidth=1.5, alpha=0.8)
        
        mean_focus = np.mean(focus_durations)
        ax.axvline(mean_focus, color='red', linestyle='--', linewidth=2, 
                  label=f'Avg: {mean_focus:.1f}s')
        
        ax.set_xlabel('Duration (seconds)', fontsize=11, fontweight='bold')
        ax.set_ylabel('Frequency', fontsize=11, fontweight='bold')
        ax.set_title('Focus Period Distribution', fontsize=13, fontweight='bold', pad=10)
        ax.legend(fontsize=10)
        ax.grid(alpha=0.3, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    
    def _plot_duration_by_emotion(self, ax):
        """Total duration per emotion"""
        emotion_durations = self.df.groupby('emotion')['duration'].sum().sort_values(ascending=True)
        colors = [self.emotion_colors.get(e, '#808080') for e in emotion_durations.index]
        
        bars = ax.barh(range(len(emotion_durations)), emotion_durations.values, 
                      color=colors, edgecolor='black', linewidth=2, alpha=0.85)
        
        ax.set_yticks(range(len(emotion_durations)))
        ax.set_yticklabels([e.title() for e in emotion_durations.index])
        ax.set_xlabel('Total Duration (seconds)', fontsize=12, fontweight='bold')
        ax.set_title('Time Spent in Each Emotion', fontsize=14, fontweight='bold', pad=10)
        ax.grid(axis='x', alpha=0.3, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        # Add value labels
        for i, (bar, val) in enumerate(zip(bars, emotion_durations.values)):
            ax.text(val + 0.5, i, f'{val:.1f}s', 
                   va='center', fontweight='bold', fontsize=10)
    
    def _plot_stability_analysis(self, ax):
        """Emotional stability over time"""
        # Group by 30-second windows
        window_size = 0.5  # minutes
        max_time = self.df['minutes_elapsed'].max()
        
        if max_time < window_size:
            ax.text(0.5, 0.5, 'Session too short\nfor stability analysis', 
                   ha='center', va='center', fontsize=12, fontweight='bold')
            ax.set_title('Emotional Stability', fontsize=14, fontweight='bold')
            ax.axis('off')
            return
        
        windows = np.arange(0, max_time + window_size, window_size)
        stability_scores = []
        
        for i in range(len(windows) - 1):
            window_data = self.df[(self.df['minutes_elapsed'] >= windows[i]) & 
                                 (self.df['minutes_elapsed'] < windows[i+1])]
            # Stability = inverse of emotion variety
            stability = 1 / (window_data['emotion'].nunique() + 1)
            stability_scores.append(stability * 5)  # Scale to 0-5
        
        window_centers = (windows[:-1] + windows[1:]) / 2
        
        ax.plot(window_centers, stability_scores, 
               linewidth=3, color='#9B5DE5', marker='o', markersize=8, alpha=0.8)
        ax.fill_between(window_centers, stability_scores, alpha=0.3, color='#9B5DE5')
        
        ax.set_xlabel('Time (minutes)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Stability Score', fontsize=12, fontweight='bold')
        ax.set_title('Emotional Stability Over Time\n(Higher = More Stable)', 
                    fontsize=13, fontweight='bold', pad=10)
        ax.set_ylim(0, 5.5)
        ax.grid(alpha=0.3, linestyle='--')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    
    def _plot_recommendations(self, ax):
        """Actionable recommendations"""
        ax.axis('off')
        
        # Generate smart recommendations
        dominant = self.data['statistics']['dominant_emotion']
        avg_duration = self.df['duration'].mean()
        stress_pct = sum(self.data['statistics']['emotion_percentages'].get(e, 0) 
                        for e in ['angry', 'fear', 'sad'])
        
        recommendations_text = """
ACTIONABLE INSIGHTS

Current Status:
  • Primary State: {dominant}
  • Avg Focus: {avg_dur:.1f}s
  
Recommendations:

""".format(
            dominant=dominant.title(),
            avg_dur=avg_duration
        )
        
        # Add context-aware recommendations
        if stress_pct > 30:
            recommendations_text += "  • HIGH STRESS DETECTED\n"
            recommendations_text += "  • Take regular breaks\n"
            recommendations_text += "  • Consider relaxation\n\n"
        elif stress_pct > 15:
            recommendations_text += "  • Moderate stress\n"
            recommendations_text += "  • Monitor workload\n\n"
        else:
            recommendations_text += "  • Stress levels healthy\n\n"
        
        if dominant == 'neutral':
            recommendations_text += "  • Add engaging activities\n"
            recommendations_text += "  • Vary tasks\n\n"
        elif dominant == 'happy':
            recommendations_text += "  • Great engagement!\n"
            recommendations_text += "  • Maintain practices\n\n"
        
        if avg_duration < 3:
            recommendations_text += "  • Short focus periods\n"
            recommendations_text += "  • Reduce distractions\n"
            recommendations_text += "  • Try 25-min focus blocks\n\n"
        
        recommendations_text += """
Expected Outcomes:
  • Better focus
  • Reduced stress
  • Higher productivity
        """
        
        ax.text(0.5, 0.5, recommendations_text, transform=ax.transAxes,
               fontsize=12, verticalalignment='center', horizontalalignment='center',
               fontfamily='monospace',
               bbox=dict(boxstyle='round,pad=1', facecolor='#FFF3E0', 
                        edgecolor='#FF9800', linewidth=3, alpha=0.9))
    
    def generate_all_slides(self, output_dir='hackathon_slides'):
        """Generate all visualization slides"""
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)
        
        print("\n" + "="*70)
        print("GENERATING PRESENTATION SLIDES")
        print("="*70)
        
        # Slide 1: Dashboard
        print("\n📊 Creating Slide 1: Dashboard...")
        self.create_dashboard(output_dir / 'slide1_dashboard.png')
        
        # Slide 2: Meeting Analysis
        print("📊 Creating Slide 2: Meeting Analysis...")
        self.create_meeting_analysis(output_dir / 'slide2_meeting_analysis.png')
        
        # Slide 3: Productivity Report
        print("📊 Creating Slide 3: Productivity Report...")
        self.create_productivity_report(output_dir / 'slide3_productivity_report.png')
        
        print("\n" + "="*70)
        print("✅ ALL SLIDES GENERATED SUCCESSFULLY!")
        print("="*70)
        print(f"\nYour presentation slides are in: {output_dir}/")
        print("  1. slide1_dashboard.png")
        print("  2. slide2_meeting_analysis.png")
        print("  3. slide3_productivity_report.png")
        print("\n🎯 Ready for your hackathon presentation!")
        print("="*70)


def main():
    """Main function"""
    import sys
    
    print("="*70)
    print("OFFICE EMOTION ANALYTICS - VISUALIZATION SUITE")
    print("="*70)
    
    if len(sys.argv) < 2:
        print("\nUsage: python office_emotion_analytics.py <emotion_data.json>")
        print("\nExample:")
        print("  python office_emotion_analytics.py emotion_data/emotion_session_20251025_204602.json")
        return
    
    json_file = sys.argv[1]
    
    try:
        analytics = OfficeEmotionAnalytics(json_file)
        analytics.generate_all_slides()
    except FileNotFoundError:
        print(f"\n❌ Error: File not found: {json_file}")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()