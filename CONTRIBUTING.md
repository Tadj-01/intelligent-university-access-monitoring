# Contribution Guidelines

Welcome to the Intelligent University Access Monitoring System project!

This document explains how all 15 teams should contribute to the central repository using GitHub Forks and Pull Requests.

## 1. Before You Start

You need:

- A GitHub account.
- Git installed on your computer.
- Python installed (if required by your module).
- Access to the central repository.

Central repository:

https://github.com/Tadj-01/intelligent-university-access-monitoring

## 2. Fork the Repository

Each team should:

1. Open the central repository.
2. Click the **Fork** button in the upper-right corner.
3. Create a fork under their own GitHub account.
4. Use their fork as their personal development copy.

You do not need to request collaborator access.

## 3. Clone Your Fork

Open a terminal and run:

```bash
git clone https://github.com/YOUR-USERNAME/intelligent-university-access-monitoring.git
cd intelligent-university-access-monitoring
```

Replace `YOUR-USERNAME` with your GitHub username.

## 4. Create a Branch

Before starting development, create a branch corresponding to your assigned module.

Example for Team SP02:

```bash
git checkout -b feature/SP02-person-detection
```

Branch naming examples:

- `feature/SP01-video-input`
- `feature/SP02-person-detection`
- `feature/SP03-person-tracking`
- `feature/SP04-facial-recognition`
- `feature/SP05-gait-recognition`
- `feature/SP06-profiles-authorizations`
- `feature/SP07-vehicle-detection`
- `feature/SP08-license-plate`
- `feature/SP09-vehicle-tracking`
- `feature/SP10-vehicle-authorization`
- `feature/SP11-alert-generation`
- `feature/SP12-dashboard`
- `feature/SP13-evaluation`
- `feature/SP14-data-protection`
- `feature/SP15-integration`

## 5. Work in Your Assigned Directory

Each team must place its implementation inside its corresponding directory under:

```text
modules/
```

For example:

```text
modules/
└── SP02_person_detection/
    ├── README.md
    ├── src/
    ├── tests/
    └── requirements.txt
```

Teams should not modify other modules without prior coordination.

## 6. Commit Your Changes

After implementing and testing your work:

```bash
git add .
git commit -m "SP02: implement person detection module"
```

Use clear and meaningful commit messages.

## 7. Push Your Branch

Upload your branch to your fork:

```bash
git push -u origin feature/SP02-person-detection
```

## 8. Open a Pull Request

1. Open your fork on GitHub.
2. Click **Contribute** or **Compare & pull request**.
3. Set the base repository to:

   `Tadj-01/intelligent-university-access-monitoring`

4. Set the base branch to `main`.
5. Select your feature branch as the compare branch.
6. Write a clear description of your implementation.
7. Submit the Pull Request.

The project maintainer will review your contribution before merging it.

## 9. Keep Your Fork Updated

Before starting new work, synchronize your fork with the central repository.

Add the central repository as an upstream remote (once):

```bash
git remote add upstream https://github.com/Tadj-01/intelligent-university-access-monitoring.git
```

Then update your local main branch:

```bash
git checkout main
git pull upstream main
git push origin main
```

Create your next feature branch from the updated main branch.

## 10. Important Rules

- Work only on your assigned module.
- Do not commit directly to the central repository.
- Do not submit unfinished or untested implementations.
- Do not upload confidential information or real identifiable surveillance footage.
- Never commit passwords, API keys, tokens, or credentials.
- Include a README explaining your module, setup, usage, and dependencies.
- Coordinate with other teams when your module depends on theirs.

## 11. Pull Request Checklist

Before submitting a Pull Request, verify:

- [ ] My changes are inside the correct module directory.
- [ ] My code is organized and documented.
- [ ] I have tested my implementation.
- [ ] I have not included confidential data or credentials.
- [ ] I have described what I implemented.
- [ ] My changes do not unintentionally overwrite another team's work.

---

**Thank you for contributing!**

Every team's contribution is part of one integrated university access monitoring system.
