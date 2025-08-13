/**
 * AIGCGS Frontend Script
 * This script handles all dynamic frontend functionality, including:
 * - Mobile sidebar toggling
 * - Dynamic form generation for the user profile
 * - Dependent dropdown logic (e.g., skills based on education)
 * - API calls to the Flask backend for saving data and getting recommendations
 * - Displaying results and opportunities in modals (pop-ups)
 * - Closing flash messages
 * - Resume upload and parsing
 */
document.addEventListener('DOMContentLoaded', () => {
    // --- Global Element Selectors ---
    const menuToggle = document.getElementById('menu-toggle');
    const sidebar = document.querySelector('.sidebar');
    const loadingOverlay = document.getElementById('loading-overlay');

    // --- Sidebar Toggle for Mobile ---
    if (menuToggle && sidebar) {
        menuToggle.addEventListener('click', () => {
            sidebar.classList.toggle('open');
        });
    }

    // --- Flash Message Closer ---
    document.querySelectorAll('.flash-close').forEach(button => {
        button.addEventListener('click', (e) => {
            e.target.closest('.flash-message').style.display = 'none';
        });
    });

    // --- Modal Handling (for all modals on any page) ---
    const modals = document.querySelectorAll('.modal');
    modals.forEach(modal => {
        const closeBtn = modal.querySelector('.modal-close');
        if (closeBtn) {
            closeBtn.addEventListener('click', () => modal.classList.add('hidden'));
        }
        modal.addEventListener('click', (e) => {
            if (e.target === modal) {
                modal.classList.add('hidden');
            }
        });
    });
    document.addEventListener('keydown', (e) => {
        if (e.key === "Escape") {
            modals.forEach(modal => modal.classList.add('hidden'));
        }
    });

    // --- Profile Page Specific Logic ---
    const profileFormContainer = document.getElementById('profile-form');
    if (profileFormContainer) {
        initializeProfilePage();
    }
    
    // --- Resume Upload Logic ---
    const uploadBtn = document.getElementById('upload-btn');
    if (uploadBtn) {
        uploadBtn.addEventListener('click', handleResumeUpload);
    }
});

/**
 * Initializes all functionality for the main profile page (index.html).
 */
function initializeProfilePage() {
    const dependencyMap = window.dependencyMap || {};
    const allOptions = dependencyMap.all_options || {};
    const userProfile = window.userProfile || null;
    const profileFormContainer = document.getElementById('profile-form');

    const formConfig = [
        { id: 'age', label: 'Your Age', type: 'number', placeholder: 'e.g., 21' },
        { id: 'gender', label: 'Your Gender', type: 'select', options: allOptions.gender || [] },
        { id: 'location', label: 'Your Location Type', type: 'select', options: allOptions.location || [] },
        { id: 'economic_status', label: 'Your Economic Status', type: 'select', options: allOptions.economic_status || [] },
        { id: 'educational_detail', label: 'Your Educational Qualification(s)', type: 'checkbox', options: allOptions.educational_detail || [] },
        { id: 'major_subjects', label: 'Your Major Subject(s)', type: 'checkbox', options: allOptions.major_subjects || [], dependsOn: 'educational_detail' },
        { id: 'skills', label: 'Your Skill(s)', type: 'checkbox', options: allOptions.skills || [], dependsOn: 'major_subjects' },
        { id: 'interests', label: 'Your Interest(s)', type: 'checkbox', options: allOptions.interests || [] },
        { id: 'languages', label: 'Your Language(s)', type: 'checkbox', options: allOptions.languages || [] },
        { id: 'other_courses', label: 'Other Courses/Certifications', type: 'checkbox', options: allOptions.other_courses || [] },
        { id: 'personality_description', label: 'Describe your personality', type: 'text', placeholder: 'e.g., Analytical, team-player, creative' },
    ];

    // --- Form Generation ---
    formConfig.forEach(field => {
        const formElement = createFormField(field);
        profileFormContainer.appendChild(formElement);
        if (field.type === 'checkbox') {
            updateCheckboxOptions(field.id, field.options);
        }
    });

    // --- Event Listeners ---
    document.getElementById('submit-btn').addEventListener('click', handleProfileSubmit);
    document.addEventListener('click', handleMultiselectToggle);
    profileFormContainer.addEventListener('change', handleFormChange);

    if (userProfile) {
        prefillForm(userProfile, formConfig);
    }
}

/**
 * Creates a single form field element based on configuration.
 */
function createFormField(field) {
    const group = document.createElement('div');
    group.className = 'form-group';
    const label = document.createElement('label');
    label.htmlFor = field.id;
    label.textContent = field.label;
    group.appendChild(label);

    if (field.type === 'number' || field.type === 'text') {
        const input = document.createElement('input');
        input.type = field.type;
        input.id = field.id;
        input.name = field.id;
        if (field.placeholder) input.placeholder = field.placeholder;
        group.appendChild(input);
    } else if (field.type === 'select') {
        const select = document.createElement('select');
        select.id = field.id;
        select.name = field.id;
        const placeholder = document.createElement('option');
        placeholder.value = "";
        placeholder.textContent = `Select...`;
        placeholder.disabled = true;
        placeholder.selected = true;
        select.appendChild(placeholder);
        (field.options || []).forEach(opt => {
            const option = document.createElement('option');
            option.value = opt;
            option.textContent = opt;
            select.appendChild(option);
        });
        group.appendChild(select);
    } else if (field.type === 'checkbox') {
        const multiSelectContainer = document.createElement('div');
        multiSelectContainer.className = 'custom-multiselect';
        const displayBox = document.createElement('div');
        displayBox.className = 'multiselect-display placeholder';
        displayBox.textContent = 'Select...';
        displayBox.dataset.fieldId = field.id;
        const checkboxContainer = document.createElement('div');
        checkboxContainer.className = 'checkbox-group';
        checkboxContainer.id = `checkbox-${field.id}`;
        multiSelectContainer.appendChild(displayBox);
        multiSelectContainer.appendChild(checkboxContainer);
        group.appendChild(multiSelectContainer);
    }
    return group;
}

/**
 * Populates or updates the options in a multi-select checkbox group.
 */
function updateCheckboxOptions(fieldId, options) {
    const checkboxContainer = document.getElementById(`checkbox-${fieldId}`);
    checkboxContainer.innerHTML = '';
    (options || []).forEach(opt => {
        const checkboxLabel = document.createElement('label');
        const checkbox = document.createElement('input');
        checkbox.type = 'checkbox';
        checkbox.name = fieldId;
        checkbox.value = opt;
        checkboxLabel.appendChild(checkbox);
        checkboxLabel.appendChild(document.createTextNode(` ${opt}`));
        checkboxContainer.appendChild(checkboxLabel);
    });
}

/**
 * Prefills the form with existing user data.
 */
function prefillForm(profile, config) {
    config.forEach(field => {
        const value = profile[field.id];
        if (value === null || value === undefined) return;
        if (field.type === 'checkbox') {
            const values = value.split(', ').filter(Boolean);
            values.forEach(v => {
                const checkbox = document.querySelector(`input[name="${field.id}"][value="${v}"]`);
                if (checkbox) checkbox.checked = true;
            });
            const firstCheckbox = document.querySelector(`input[name="${field.id}"]`);
            if (firstCheckbox) firstCheckbox.dispatchEvent(new Event('change', { bubbles: true }));
        } else {
            const element = document.getElementById(field.id);
            if(element) element.value = value;
        }
    });
}

/**
 * Handles changes to the form, updating dependent fields and multi-select displays.
 */
function handleFormChange(event) {
    const changedElement = event.target;
    const parentId = changedElement.name;

    if (changedElement.type === 'checkbox') {
        const container = changedElement.closest('.checkbox-group');
        const displayBox = container.previousElementSibling;
        const checked = Array.from(container.querySelectorAll('input:checked')).map(cb => cb.value);
        if (checked.length > 0) {
            displayBox.textContent = checked.join(', ');
            displayBox.classList.remove('placeholder');
        } else {
            displayBox.textContent = 'Select...';
            displayBox.classList.add('placeholder');
        }
    }

    const dependencyMap = window.dependencyMap || {};
    const allOptions = dependencyMap.all_options || {};
    const formConfig = window.formConfig || []; // Assuming formConfig is globally available or passed
    const dependentField = formConfig.find(f => f.dependsOn === parentId);
    
    if (dependentField) {
        const selectedParentOptions = Array.from(document.querySelectorAll(`input[name="${parentId}"]:checked`)).map(cb => cb.value);
        let newChildOptions = new Set();
        if (selectedParentOptions.length > 0) {
            selectedParentOptions.forEach(parentOpt => {
                const childOpts = (dependencyMap[parentId]?.[parentOpt] || []).map(o => typeof o === 'object' ? o.option : o);
                childOpts.forEach(opt => newChildOptions.add(opt));
            });
        } else {
            (allOptions[dependentField.id] || []).forEach(opt => newChildOptions.add(opt));
        }
        updateCheckboxOptions(dependentField.id, Array.from(newChildOptions).sort());
        const dependentDisplay = document.querySelector(`.multiselect-display[data-field-id="${dependentField.id}"]`);
        if (dependentDisplay) {
            dependentDisplay.textContent = 'Select...';
            dependentDisplay.classList.add('placeholder');
        }
    }
}

/**
 * Toggles the visibility of multi-select dropdowns.
 */
function handleMultiselectToggle(event) {
    const displayBox = event.target.closest('.multiselect-display');
    if (displayBox) {
        const fieldId = displayBox.dataset.fieldId;
        const checkboxGroup = document.getElementById(`checkbox-${fieldId}`);
        checkboxGroup.classList.toggle('visible');
    } else if (!event.target.closest('.custom-multiselect')) {
        document.querySelectorAll('.checkbox-group.visible').forEach(group => group.classList.remove('visible'));
    }
}

/**
 * Collects all data from the profile form into a single object.
 */
function collectFormData() {
    const profile = {};
    const formConfig = window.formConfig || [];
    formConfig.forEach(field => {
        if (field.type === 'checkbox') {
            const checked = Array.from(document.querySelectorAll(`input[name="${field.id}"]:checked`)).map(cb => cb.value);
            profile[field.id] = checked.join(', ');
        } else {
            const element = document.getElementById(field.id);
            if(element) profile[field.id] = element.value;
        }
    });
    return profile;
}

/**
 * Handles the submission of the profile form, sending data to the backend.
 */
async function handleProfileSubmit() {
    document.getElementById('loading-overlay').classList.remove('hidden');
    const userProfileData = collectFormData();
    try {
        const response = await fetch('/api/save_and_recommend', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(userProfileData),
        });
        const result = await response.json();
        if (result.success) {
            displayRecommendationsInModal(result);
        } else {
            alert(`Error: ${result.message}`);
        }
    } catch (error) {
        console.error('Error submitting profile:', error);
        alert('An unexpected error occurred. Please try again.');
    } finally {
        document.getElementById('loading-overlay').classList.add('hidden');
    }
}

/**
 * Handles the resume file upload and sends it to the backend for parsing.
 */
async function handleResumeUpload() {
    const resumeInput = document.getElementById('resume-upload');
    if (resumeInput.files.length === 0) {
        alert('Please select a resume file.');
        return;
    }
    const formData = new FormData();
    formData.append('resume', resumeInput.files[0]);
    
    document.getElementById('loading-overlay').classList.remove('hidden');

    try {
        const response = await fetch('/api/parse_resume', {
            method: 'POST',
            body: formData
        });
        const result = await response.json();

        if (result.success) {
            const formConfig = window.formConfig || [];
            prefillForm(result.data, formConfig);
            alert('Profile populated from resume! Please review and complete any remaining fields.');
        } else {
            alert('Error parsing resume: ' + result.error);
        }
    } catch (error) {
        console.error('Error uploading resume:', error);
        alert('An unexpected error occurred during upload.');
    } finally {
        document.getElementById('loading-overlay').classList.add('hidden');
    }
}

/**
 * Displays the recommendation results in a modal.
 */
function displayRecommendationsInModal(result) {
    const resultsModal = document.getElementById('results-modal');
    const jobList = document.getElementById('job-list');
    const courseList = document.getElementById('course-list');
    jobList.innerHTML = '';
    courseList.innerHTML = '';
    
    result.recommendations.forEach(rec => {
        const li = document.createElement('li');
        li.textContent = rec;
        // You can also add the narrative and explanation here
        // const narrative = result.narratives[rec];
        // const explanation = result.explanations[rec];
        if (result.class_types.jobs.includes(rec)) {
            jobList.appendChild(li);
        } else if (result.class_types.courses.includes(rec)) {
            courseList.appendChild(li);
        }
    });
    resultsModal.classList.remove('hidden');
}

/**
 * Fetches and displays opportunities in a modal.
 * This function is made global so it can be called from onclick attributes.
 */
window.exploreOpportunity = async function(recommendationName) {
    const modal = document.getElementById('opportunity-modal');
    const modalTitle = document.getElementById('modal-title');
    const opportunityContent = document.getElementById('opportunity-content');
    
    modalTitle.textContent = `Available Opportunities for: ${recommendationName}`;
    modal.classList.remove('hidden');
    opportunityContent.innerHTML = `<div class="modal-loading"><div class="spinner"></div><p>Fetching opportunities...</p></div>`;

    try {
        const response = await fetch('/api/get_opportunities', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({fit_name: recommendationName})
        });
        const data = await response.json();
        if (data.success) {
            displayOpportunitiesInModal(data.opportunities);
        } else {
            opportunityContent.innerHTML = `<p>Error: ${data.message}</p>`;
        }
    } catch (error) {
        console.error('Error fetching opportunities:', error);
        opportunityContent.innerHTML = `<p>An unexpected error occurred.</p>`;
    }
}

/**
 * Renders the fetched opportunities into the modal's body.
 */
function displayOpportunitiesInModal(opportunities) {
    const opportunityContent = document.getElementById('opportunity-content');
    let content = '';
    if (opportunities.courses && opportunities.courses.length > 0) {
        content += '<h4>📚 Available Courses</h4><div class="data-grid">';
        opportunities.courses.forEach(course => {
            content += `<div class="opportunity-card"><h5>${course.course_name}</h5><p><strong>Institution:</strong> ${course.institution}</p></div>`;
        });
        content += '</div>';
    }
    if (opportunities.jobs && opportunities.jobs.length > 0) {
        content += '<h4 style="margin-top: 1.5rem;">💼 Available Jobs</h4><div class="data-grid">';
        opportunities.jobs.forEach(job => {
            content += `<div class="opportunity-card"><h5>${job.job_title}</h5><p><strong>Company:</strong> ${job.company}</p><p><strong>Location:</strong> ${job.job_location}</p></div>`;
        });
        content += '</div>';
    }
    if (content === '') {
        content = '<p>No specific opportunities found for this recommendation at the moment.</p>';
    }
    opportunityContent.innerHTML = content;
}
